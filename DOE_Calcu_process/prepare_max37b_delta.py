#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""准备 MAX37B 三种舵偏的 Sculptor 外形、配平点工况及 CBAERO 输入。

默认实际运行 Sculptor，但不启动 CBSETUP/CBAERO；--check 只读检查。
副翼正偏转固定为 L=+10、R=-10 度。按指定质量重算1g升力平衡攻角，指定BASIC质心作为力矩参考点。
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
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

import batch_max37b_cbaero as batch
from batch_sculptor_doe import (cas_nodes, find_executable, make_def, only_file,
                                read_cases, read_text, run_bat)
from cas2msh import convert_one
from extract_cbaero_coefficients import calculate_alpha_trim, SUCCESS, MASS_KG, GRAVITY_M_S2
from max37b_common import (DATA_DIR, DEFAULT_DOE, DEFAULT_ROOT, MORPH_COLUMNS,
                          OUTPUT_HEADERS, integer, number, parameter_key,
                          read_shapes, read_table, record_stage, reject_input_overwrite)
from prepare_ma37b_base_cbaero import check_content, write_content
from prepare_max37b_cbaero import plan_projects, project_tag, read_conditions, write_project

DEFAULT_DELTA = DATA_DIR / "MAX37B_DOE_BGparam_Delta"
DEFAULT_COEFFICIENTS = DEFAULT_ROOT / "results_analysis" / "MAX37B_DOE_BGparam_coefficients.xlsx"
DEFAULT_SETUP = DATA_DIR / "CBAERO" / "Batch_test" / "test_1" / "test_1.stp"
RUNTIME = Path.home() / ".cache" / "codex-runtimes" / "codex-primary-runtime" / "dependencies"
VARIANTS = (("De_m15", -15.0, 0.0), ("De_p15", 15.0, 0.0), ("Da_p10", 0.0, 10.0))
DEFAULT_MASS_KG = 33949.75773706909
DEFAULT_CG_M = (16.378175338875263, 0.00003662496666125486, 0.3702059075705487)


def cg_text(cg_m):
    return "(" + ", ".join(repr(float(value)) for value in cg_m) + ")"


def read_trim_points(shapes, conditions, coefficients, mass_kg=None, cg_m=None):
    """核对原工况/CL来源；显式指定质量时重算，不沿用旧表的alpha_trim。"""
    legacy = mass_kg is None
    mass_kg = MASS_KG if legacy else number(mass_kg, "质量kg", positive=True)
    if cg_m is not None:
        if len(cg_m) != 3:
            raise ValueError("BASIC质心必须有三个坐标")
        cg_m = tuple(number(value, "BASIC质心m") for value in cg_m)
    cases_by_shape = read_conditions(conditions, shapes)
    _, original_rows = read_table(conditions, OUTPUT_HEADERS)
    _, extracted = read_table(coefficients, (*OUTPUT_HEADERS, "alpha_trim", "CL", "外形序号", "提取状态"))
    originals = {integer(row["序号"], "源工况序号", allow_zero=True): row for row in original_rows}
    rows = {}
    for row in extracted:
        serial = integer(row["序号"], "提取工况序号", allow_zero=True)
        if serial in rows or serial not in originals:
            raise ValueError(f"提取表工况序号重复或未匹配源工况：{serial}")
        source = originals[serial]
        for column in OUTPUT_HEADERS:
            if column == "CG":
                if str(row[column]).replace(" ", "") != str(source[column]).replace(" ", ""):
                    raise ValueError(f"提取表与源工况 CG 不一致：{serial}")
            elif not math.isclose(number(row[column], column), number(source[column], column), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"提取表与源工况不一致：{serial} / {column}")
        if row["提取状态"] != SUCCESS:
            raise ValueError(f"提取数据尚未通过读取检查：工况 {serial}，{row['提取状态']}")
        rows[serial] = row
    if set(rows) != set(originals):
        raise ValueError("提取表未覆盖原始工况总表的全部工况")
    result = {}
    for shape in shapes:
        groups = {}
        for case in cases_by_shape[shape["name"]]:
            row = rows[int(case["case_id"])]
            if integer(row["外形序号"], "外形序号", allow_zero=True) != shape["id"] or parameter_key(row[c] for c in MORPH_COLUMNS) != shape["key"]:
                raise ValueError(f"提取数据与 DOE 外形错配：{shape['name']}")
            groups.setdefault((case["height_km"], case["mach"]), []).append(case)
        if len(groups) != 5 or len({key[1] for key in groups}) != 5:
            raise ValueError(f"{shape['name']} 必须有五组不同 Ma 的高度/Mach 配对")
        points = []
        for _, cases in groups.items():
            first = cases[0]
            values = {int(case["case_id"]): (number(rows[int(case["case_id"])]["CL"], "CL"),) for case in cases}
            trim, note = calculate_alpha_trim(cases, values, mass_kg)
            if trim is None:
                raise ValueError(f"配平攻角无法由原始 β=0 升力曲线复现：{shape['name']} / Ma{first['mach']}；{note}")
            if legacy:
                for case in cases:
                    value = number(rows[int(case["case_id"])]["alpha_trim"], "原alpha_trim")
                    if not math.isclose(value, trim, rel_tol=0, abs_tol=1e-8):
                        raise ValueError(f"原质量的alpha_trim无法复现：{shape['name']} / Ma{first['mach']}")
            point = dict(first, alpha_deg=trim, beta_deg=0.0)
            tag = project_tag(point["height_km"], point["mach"])
            template = shape["folder"] / "CBAERO" / tag / (shape["name"] + "_" + tag + ".cbaero")
            references, axes = batch.read_control(template)
            for field, value in (("Sref", point["sref"]), ("Cref", point["cref"]), ("Bref", point["bref"]), ("scale", 1.0),
                                 ("X_cg", 0.0), ("Y_cg", 0.0), ("Z_cg", 0.0)):
                if not math.isclose(references[field], value, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"源 CBAERO 参考量与工况表不一致：{template} / {field}")
            if len(axes[0]) != 1 or len(axes[1]) != 1 or not math.isclose(axes[0][0], point["mach"], abs_tol=1e-12) or not math.isclose(axes[1][0], point["q_bar"], rel_tol=1e-10):
                raise ValueError(f"源 CBAERO 的 Ma/动压不匹配：{template}")
            point["template"] = template
            point["mass_kg"] = mass_kg
            if cg_m is not None:
                point["cg_m"] = list(cg_m)
            points.append(point)
        result[shape["name"]] = points
    return result


def geometry_plans(root, shapes, groups, source, executable):
    mdf, definition = only_file(source, ".mdf"), only_file(source, ".def")
    shared = root / "Sculptor_source"
    inputs = [p for p in source.iterdir() if p.is_file() and p.suffix.lower() not in (".bat", ".def", ".log")]
    for suffix in (".cas", ".vol", ".stu", ".spm"):
        if not mdf.with_suffix(suffix).is_file():
            raise FileNotFoundError(f"Sculptor 共用工程缺少 {suffix}：{source}")
    for path in inputs:
        target = shared / path.name
        if target.exists() and (not target.is_file() or not filecmp.cmp(path, target, shallow=False)):
            raise FileExistsError(f"共用 Sculptor 输入冲突，未覆盖：{target}")
    expected_nodes = cas_nodes(mdf.with_suffix(".cas"))
    plans = []
    for shape in shapes:
        for tag, de, da in VARIANTS:
            folder = root / shape["name"] / tag
            name = shape["name"] + "_" + tag
            values = dict(groups[shape["id"]])
            values.update(Elev_deg=de, L_aileron_deg=da, R_aileron_deg=-da)
            # Sculptor 3.8 从工作目录寻找 VOL/STU/CAS；MDF 用纯文件名，不能带子目录。
            text = make_def(read_text(definition), mdf.name, values,
                            "../" + (folder / (name + ".cas")).relative_to(root).as_posix())
            bat = ('@echo off\r\nsetlocal\r\ncd /d "%~dp0..\\..\\Sculptor_source"\r\n'
                   f'start "" /wait "{executable}" -d "%~dp0{name}.def"\r\nexit /b %errorlevel%\r\n')
            for suffix, content in ((".def", text.encode("ascii")), (".bat", bat.encode("ascii"))):
                check_content(folder / (name + suffix), content)
            cas, log = folder / (name + ".cas"), folder / (name + ".log")
            if cas.exists() and (not log.is_file() or not (folder / (name + ".def")).is_file()):
                raise FileExistsError(f"已有 CAS 缺少 DEF/原生完成日志，未覆盖：{folder}")
            if log.exists() and not cas.is_file():
                raise FileExistsError(f"已有失败/中断现场，未覆盖：{folder}")
            plans.append(dict(shape=shape, name=name, tag=tag, folder=folder, cas=cas,
                              msh=cas.with_suffix(".msh"), definition=text.encode("ascii"), bat=bat.encode("ascii"),
                              delta_e=de, delta_a=da, expected_nodes=expected_nodes))
    return inputs, shared, plans


def prepare_geometry(plans, inputs, shared, signature, timeout):
    shared.mkdir(parents=True, exist_ok=True)
    for source in inputs:
        target = shared / source.name
        if not target.exists():
            shutil.copy2(source, target)
    for index, plan in enumerate(plans, 1):
        folder, name = plan["folder"], plan["name"]
        folder.mkdir(parents=True, exist_ok=True)
        write_content(folder / (name + ".def"), plan["definition"])
        write_content(folder / (name + ".bat"), plan["bat"])
        reused = plan["cas"].exists()
        print(f"[几何 {index}/{len(plans)}] {'核对复用' if reused else '运行 Sculptor'} {name}", flush=True)
        if not reused:
            run_bat(folder / (name + ".bat"), timeout)
        log = folder / (name + ".log")
        node_count = cas_nodes(plan["cas"])
        log_text = read_text(log) if log.is_file() else "缺少原生日志"
        finished = re.search(r"(?m)^Finished processing (?:.*[/\\])?" + re.escape(name) + r"\.def\.\s*$", log_text)
        if node_count != plan["expected_nodes"] or not finished:
            raise RuntimeError(f"Sculptor 节点数 {node_count}/{plan['expected_nodes']} 或原生完成记录不完整：{folder}\n{log_text[-1200:]}")
        # 重跑时在临时目录转换并逐字节核对，保留正式 MSH 的原字节与修改时间。
        with TemporaryDirectory(prefix="max37b_delta_mesh_") as temporary:
            converted = convert_one(plan["cas"], Path(temporary), 0.001)
            if batch.mesh_signature(converted) != signature:
                raise ValueError(f"舵偏 MSH 拓扑不匹配 STP 设置：{name}")
            write_content(plan["msh"], converted.read_bytes())
        from project_io.cbaero_fem_reader import read_native_msh
        mesh, zero = read_native_msh(plan["msh"]), read_native_msh(plan["shape"]["msh"])
        if not np.array_equal(mesh.connectivity, zero.connectivity) or not np.array_equal(mesh.region_ids, zero.region_ids):
            raise ValueError(f"舵偏与零舵偏 MSH 的节点对应关系改变：{name}")
        moved = np.linalg.norm(mesh.xyz - zero.xyz, axis=1)
        regions = (4,) if plan["delta_e"] else (6, 10)
        if any(moved[np.unique(mesh.connectivity[mesh.region_ids == region]) - 1].max() < 1e-6 for region in regions):
            raise ValueError(f"目标舵面没有产生有效位移：{name}")
        print(f"  [通过] CAS/MSH 完整；最大节点位移 {moved.max():.9g} m", flush=True)


def delta_cases(plans, points):
    rows, projects = [], []
    for plan in plans:
        shape = plan["shape"]
        for point in points[shape["name"]]:
            case = dict(point, case_id=str(len(rows)))
            rows.append([len(rows), *shape["parameters"], case["sref"], case["cref"], case["bref"], cg_text(case["cg_m"]),
                         case["height_km"], case["rho"], case["sound_speed"], case["mach"], case["q_kpa"],
                         case["alpha_deg"], 0.0, plan["delta_e"], plan["delta_a"]])
            projects.append((plan, case))
    return rows, projects


# 与现有 Python 流程共用输入读取；Excel 使用本机已安装的 Artifact Tool 导出。
# JS 构建器只存在于自动清理的临时目录，不向工作目录留下中间 JSON/预览。
WORKBOOK_BUILDER = r'''
import fs from 'node:fs/promises';
import {Workbook, SpreadsheetFile} from '@oai/artifact-tool';
const [dataPath, outputPath, previewPath] = process.argv.slice(2);
const data = JSON.parse(await fs.readFile(dataPath, 'utf8'));
const wb = Workbook.create();
const sh = wb.worksheets.add('Sheet1');
const end = data.rows.length + 1;
sh.getRange(`A1:Q${end}`).values = [data.headers, ...data.rows];
sh.getRange(`A1:Q${end}`).format.font = {name:'Arial',size:11};
sh.getRange(`A1:Q${end}`).format.rowHeight = 20;
sh.getRange(`A1:Q${end}`).format.verticalAlignment = 'center';
sh.getRange('A1:Q1').format.font = {name:'Arial',size:11,bold:true};
sh.getRange('A1:Q1').format.wrapText = true;
sh.getRange('A1:Q1').format.horizontalAlignment = 'center';
sh.getRange('A1:Q1').format.rowHeight = 38;
const widths = [8,20,20,17,18,18,18,82,13,19,18,12,24,20,17,18,18];
const formats = ['0','0.000000','0.000000','0.000000','0.000000','0.000000','0.000000','@',
                 '0.0','0.000000000','0.000000','0.0','0.000000000','0.000000000','0.0','0.0','0.0'];
for (let i=0;i<17;i++) {
  const col = String.fromCharCode(65+i);
  sh.getRange(`${col}1:${col}${end}`).format.columnWidth = widths[i];
  sh.getRange(`${col}2:${col}${end}`).setNumberFormat(formats[i]);
}
sh.showGridLines = true;
sh.freezePanes.freezeRows(1);
wb.recalculate();
const errors = await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!',
  options:{useRegex:true,maxResults:20},maxChars:1500});
console.log(errors.ndjson);
console.log((await wb.inspect({kind:'table',range:'Sheet1!A1:Q3',include:'values',tableMaxRows:3,tableMaxCols:17,maxChars:2600})).ndjson);
if (previewPath) {
  const preview = await wb.render({sheetName:'Sheet1',range:'I1:Q7',scale:1.5,format:'png'});
  await fs.writeFile(previewPath,new Uint8Array(await preview.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(wb)).save(outputPath);
'''


def rows_match(actual, expected):
    if len(actual) != len(expected):
        return False
    for left, right in zip(actual, expected):
        if len(left) != len(right):
            return False
        for a, b in zip(left, right):
            if isinstance(b, (int, float)):
                if not isinstance(a, (int, float)) or isinstance(a, bool) or not math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-13):
                    return False
            elif a != b:
                return False
    return True


def write_workbook(output, rows, preview=None):
    if output.exists():
        headers, existing = read_table(output, OUTPUT_HEADERS)
        if headers != OUTPUT_HEADERS or not rows_match([list(row.values()) for row in existing], rows):
            raise FileExistsError(f"已有舵偏工况表内容不同，未覆盖：{output}")
        print(f"[工况表] 内容一致，复用 {output}", flush=True)
        return
    node = RUNTIME / "node" / "bin" / "node.exe"
    modules = RUNTIME / "node" / "node_modules"
    if not node.is_file() or not (modules / "@oai" / "artifact-tool").is_dir():
        raise FileNotFoundError(f"缺少工作簿导出运行库：{node} / {modules / '@oai/artifact-tool'}")
    temporary_output = None
    try:
        with TemporaryDirectory(prefix="max37b_delta_excel_") as directory:
            staging = Path(directory)
            # mklink /J 不需要管理员权限；TemporaryDirectory 仅删除此临时联接。
            subprocess.run([str(Path(os.environ.get("COMSPEC", "C:/Windows/System32/cmd.exe"))), "/d", "/c", "mklink", "/J",
                            str(staging / "node_modules"), str(modules)], check=True, capture_output=True)
            (staging / "build.mjs").write_text(WORKBOOK_BUILDER, encoding="utf-8")
            (staging / "data.json").write_text(json.dumps(dict(headers=OUTPUT_HEADERS, rows=rows), ensure_ascii=False), encoding="utf-8")
            with NamedTemporaryFile(dir=output.parent, prefix=".max37b_delta_", suffix=".xlsx", delete=False) as stream:
                temporary_output = Path(stream.name)
            subprocess.run([str(node), str(staging / "build.mjs"), str(staging / "data.json"), str(temporary_output),
                            str(preview) if preview else ""], check=True, timeout=180)
            headers, checked = read_table(temporary_output, OUTPUT_HEADERS)
            if headers != OUTPUT_HEADERS or not rows_match([list(row.values()) for row in checked], rows):
                raise RuntimeError("舵偏工况表导出回读与计划数据不一致")
            if output.exists():
                raise FileExistsError(f"输出在准备期间被创建，未覆盖：{output}")
            temporary_output.replace(output)
    finally:
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)
            Path(str(temporary_output) + ".inspect.ndjson").unlink(missing_ok=True)
    print(f"[工况表] {len(rows)} 行、17 列；{output}", flush=True)


def launcher_content(setup):
    runner = Path(__file__).resolve().with_name("batch_max37b_cbaero.py")
    return ("\r\n".join([
        "@echo off", "chcp 65001 >nul", "setlocal",
        f'set "pyExe={sys.executable}"', f'set "runner={runner}"', 'set "projectRoot=%~dp0."',
        f'set "setupTemplate={setup}"',
        '"%pyExe%" -B -X utf8 "%runner%" --root "%projectRoot%" --setup-template "%setupTemplate%" --resume --solver-mode auto --run',
        'set "exitCode=%errorlevel%"', "echo.",
        'if "%exitCode%"=="0" (echo 舵偏气动批处理完成。) else (echo 批处理失败，错误码：%exitCode%)',
        "echo 按任意键退出...", "pause >nul", "exit /b %exitCode%", ""]) ).encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_DELTA)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--doe", type=Path, default=DEFAULT_DOE)
    parser.add_argument("--conditions", type=Path, default=DATA_DIR / "MAX37B计算工况.xlsx")
    parser.add_argument("--coefficients", type=Path, default=DEFAULT_COEFFICIENTS)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "MAX37B计算工况_Delta.xlsx")
    parser.add_argument("--setup-template", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--mass-kg", type=float, default=DEFAULT_MASS_KG, help="1g升力平衡质量kg；从CL重算，不使用源表旧alpha_trim")
    parser.add_argument("--cg", type=float, nargs=3, default=DEFAULT_CG_M, metavar=("X", "Y", "Z"), help="BASIC系质心m，作为本批CBAERO力矩参考点")
    parser.add_argument("--sculptor-exe", type=Path)
    parser.add_argument("--timeout", type=float, default=600.0, help="单个 Sculptor 外形的超时秒数")
    parser.add_argument("--check", action="store_true", help="只检查来源/冲突并列出数量，不写入或运行")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    root = args.root.resolve()
    started = False
    try:
        source_root, doe, conditions, coefficients, output, setup_path = (
            p.resolve() for p in (args.source_root, args.doe, args.conditions, args.coefficients, args.output, args.setup_template))
        if root == source_root or root.is_relative_to(source_root) or source_root.is_relative_to(root):
            raise ValueError("舵偏输出目录必须与零舵偏项目分开，且不能互相包含")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout 必须为正的有限秒数")
        reject_input_overwrite(output, (doe, conditions, coefficients))
        if output.suffix.lower() != ".xlsx" or not output.parent.is_dir():
            raise ValueError("工况输出必须是已有目录中的 .xlsx 文件")
        shapes = read_shapes(doe, source_root)
        points = read_trim_points(shapes, conditions, coefficients, args.mass_kg, args.cg)
        source = DATA_DIR / "sculptor" / "MA37B_Base"
        executable = find_executable(args.sculptor_exe, read_text(only_file(source, ".bat")))
        groups = {case["id"]: case["values"] for case in read_cases(doe, DATA_DIR / "MAX37B_sculptor_param.xlsx")}
        setup = batch.load_template(setup_path)
        inputs, shared, plans = geometry_plans(root, shapes, groups, source, executable)
        rows, planned = delta_cases(plans, points)
        bat = root / "run_cbaero_batch.bat"
        bat_bytes = launcher_content(setup_path)
        check_content(bat, bat_bytes)
        if output.exists():
            headers, old = read_table(output, OUTPUT_HEADERS)
            if headers != OUTPUT_HEADERS or not rows_match([list(row.values()) for row in old], rows):
                raise FileExistsError(f"工况表冲突，未覆盖：{output}")
        print(f"[检查] {len(shapes)} 个原始外形 -> {len(plans)} 个舵偏外形、{len(rows)} 个单工况项目", flush=True)
        print("[口径] De=-15/+15 时 Da=0；Da=+10 时 De=0、左+10右-10；Alpha=新质量重算alpha_trim、Beta=0", flush=True)
        print(f"[质量/质心] mass={args.mass_kg:.17g} kg；rCGBASIC={cg_text(args.cg)} m；Alpha由原CL重新求L=mg", flush=True)
        if args.check:
            print("[完成] 只检查，未写入或启动程序。", flush=True)
            return 0
        root.mkdir(parents=True, exist_ok=True)
        started = True
        record_stage(root, "舵偏准备", [f"最终采用父级任务：{root}；状态：PREPARING_GEOMETRY",
            f"来源：{doe} -> 变构参数；{coefficients} -> 原CL；按mass={args.mass_kg:.17g}kg、1g、β=0重新求升力平衡攻角",
            "本次生成舵偏几何，随后准备工况/输入；CBAERO 求解由用户手动启动"])
        prepare_geometry(plans, inputs, shared, setup["signature"], args.timeout)
        project_plans = []
        for plan, case in planned:
            shape = dict(name=plan["name"], folder=plan["folder"], msh=plan["msh"])
            project_plans.extend(plan_projects([shape], {shape["name"]: [case]}, case["template"]))
        # 已有输入先统一检查，再写入；不同的旧输入/结果均由原准备器拒绝覆盖。
        for index, plan in enumerate(project_plans, 1):
            write_project(plan)
            print(f"[项目 {index}/{len(project_plans)}] {'复用' if plan['reused'] else '生成'} {plan['input'].stem}", flush=True)
        write_workbook(output, rows)
        # 只初始化文本配置及记录，绝不传 --run；BAT 才是后续求解入口。
        if batch.main(["--root", str(root), "--setup-template", str(setup_path), "--prepare-only", "--resume"]):
            raise RuntimeError("CBAERO 文本配置初始化失败，请查看 results_analysis/analysis_summary.json")
        write_content(bat, bat_bytes)
        summary = dict(stage="MAX37B_DELTA_PREPARATION", state="PREPARED_NOT_RUN", mass_kg=args.mass_kg,
                       cg_basic_m=list(args.cg), trim_definition="beta=0, delta_e=delta_a=0, q*Sref*CL=mass*g0; piecewise linear; no extrapolation",
                       gravity_m_s2=GRAVITY_M_S2, moment_reference="specified_BASIC_CG", shape_count=len(shapes),
                       deflected_shape_count=len(plans), case_count=len(rows), conditions=str(output),
                       coefficients_source=str(coefficients), solver_started=False)
        batch.atomic_write(root/"results_analysis/delta_preparation.json", (json.dumps(summary, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))
        description = root/"results_analysis/文件说明.txt"
        description.write_text(description.read_text(encoding="utf-8") +
            "delta_preparation.json：本次质量、BASIC质心、升力平衡口径及915项目准备状态；质量和质心供后续舵偏提取核对。\n", encoding="utf-8")
        record_stage(root, "舵偏准备", [
            f"最终采用父级任务：{root}；状态：PREPARED_NOT_RUN；{len(shapes)} 原外形/{len(plans)} 舵偏外形/{len(rows)} 项目及工况",
            f"入口：{Path(__file__).resolve()}；启动计算：{bat}",
            f"来源：{doe} -> 编号及三变构参数；{conditions} -> 原始工况/参考量；{coefficients} -> 原CL；旧alpha_trim不沿用",
            f"来源：{source} -> 每次从同一原始 Sculptor 工程重新加载，变构后设置舵偏；不累加上一算例变形",
            f"来源：零舵偏项目各自 .cbaero -> 保留对应 Ma 的模型设置；{setup_path} -> 同拓扑面元设置",
            "De_m15：Delta_e=-15、Delta_a=0；De_p15：Delta_e=+15、Delta_a=0；Da_p10：Delta_e=0、Delta_a=+10（L=+10、R=-10）deg",
            f"Alpha=同一零舵偏外形/高度/Ma 的新alpha_trim（β=0、质量{args.mass_kg:.17g}kg、g={GRAVITY_M_S2}、L=mg）；Beta=0deg",
            "alpha_trim 是既有升力平衡攻角；舵偏后不重新配平，也不表示俯仰力矩已经平衡",
            f"Sref/Cref/Bref沿用对应零舵偏外形；新CBAERO力矩参考点为rCGBASIC={cg_text(args.cg)}m；源系数仍关于原点，不改写来源",
            "H为位势高度，rho/a/q已由原工况读取并用US1976核对；q(kPa)/100转bar；CAS毫米转MSH米，scale=1",
            f"工况输出：{output}；17列，序号从0连续；每外形的每个舵偏在各Ma仅1个工况，无Ma/q/alpha交叉组合",
            "目录：Sculptor_source/共用工程一份；原外形编号/De_m15、De_p15、Da_p10/分别为独立舵偏几何",
            "各舵偏目录存同名BAT/CAS/DEF/LOG/MSH；CBAERO/H高度km_Ma马赫数/为各自独立求解目录",
            "已完成Sculptor几何、网格、工况及CBAERO文本初始化；没有启动CBSETUP/CBAERO或修改零舵偏来源与历史结果",
            "求解设置与容差沿用来源主控及STP/OPT；准备完成不代表气动方法或工程精度验收",
            "后续求解状态：results_analysis/analysis_summary.json；原始DOE目录及其它已有目录本次仅只读使用",
        ])
        print(f"[完成] {len(plans)} 个舵偏外形、{len(rows)} 个项目已准备；求解未启动。\n启动文件：{bat}", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        if started:
            record_stage(root, "舵偏准备", ["状态：PREPARATION_FAILED；未启动 CBAERO 求解",
                f"失败原因：{exc}", "保留失败现场；修复原因后先检查，不自动覆盖已有不同输入或失败日志"])
            if not (root / "results_analysis" / "analysis_summary.json").exists():
                batch.save_summary(root, setup, "text", [], "PREPARATION_FAILED", error=str(exc))
        print(f"[错误] 舵偏输入准备停止：{exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
