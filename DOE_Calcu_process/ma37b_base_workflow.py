#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MA37B基准三参数DOE、零舵偏准备/提取、配平点舵偏及优化基准后的变构准备。

prepare/prepare-delta/prepare-morph只调用Sculptor准备几何及CBAERO文本输入；
CBAERO求解只由输出目录的run_cbaero_batch.bat启动。
"""
import argparse
import ast
import contextlib
import io
from itertools import product
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import batch_max37b_cbaero as batch
from batch_sculptor_doe import make_def, read_text, only_file, find_executable, run_bat, cas_nodes
from cas2msh import convert_one
from extract_cbaero_coefficients import (EXTRA_HEADERS, SUCCESS,
    calculate_alpha_trim, extract_project, load_completion_records)
from extract_max37b_delta_coefficients import write_book, book_matches, same_value
from generate_max37b_conditions import read_flight_points, geometry_reference
from generate_max37b_doe import latin_hypercube, read_ranges
from max37b_common import (DATA_DIR, DEFAULT_ROOT, MORPH_COLUMNS, OUTPUT_HEADERS,
    number, integer, parameter_key, read_table, record_stage, reject_input_overwrite)
from prepare_ma37b_base_cbaero import check_content, write_content
from prepare_max37b_cbaero import plan_projects, write_project, project_tag
from prepare_max37b_delta import DEFAULT_MASS_KG, DEFAULT_CG_M, VARIANTS, cg_text

BODY_COLUMNS = ("Lhead", "Hbody", "Wbody")
BODY_BOUNDS = ((-1000.0, 1000.0), (0.0, 500.0), (-500.0, 500.0))
DEFAULT_BASE = DATA_DIR/"MA37B_DOE_Base_New"
DEFAULT_SOURCE = DATA_DIR/"sculptor/MA37B_Base_New"
DEFAULT_SETUP = DATA_DIR/"CBAERO/Batch_test/test_1/test_1.stp"
STAGE = "MA37B基准优化气动流程"


def headers_for(columns):
    return ("序号", *columns, *OUTPUT_HEADERS[4:])


def condition_headers(config):
    base = headers_for(config['columns'])
    return (*base, 'Mass (kg)', 'n_z') if config.get('structure_config') else base


def shape_mass(config, shape):
    if not config.get('structure_config'):
        return config['mass_kg'], config['cg_basic_m']
    root = Path(config['source_root']) if config['mode'] == 'delta' else Path(config['root'])
    name = root.name+'_'+str(shape['id'])
    path = root/name/'structure/results_analysis/mass_properties.json'
    state = json.loads(path.read_text(encoding='utf-8'))
    if state.get('status') != 'PASS' or state.get('shape_id') != shape['id']:
        raise ValueError(f'构型结构质量未通过输入/回读检查：{path}')
    return number(state['mass_kg'], '结构质量kg', positive=True), [number(v, 'BASIC质心m') for v in state['cg_m']]


def load_config(root):
    path = Path(root)/"workflow_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少流程配置，请先运行prepare或prepare-delta：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("stage") != STAGE or Path(data["root"]).resolve() != Path(root).resolve():
        raise ValueError(f"流程标识或根目录不匹配：{path}")
    return data


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode("utf-8")


def source_groups(source):
    text = read_text(only_file(source, ".vol"))
    names = re.findall(r"(?m)^\t([A-Za-z_]\w*)\s*$", text)
    required = {*BODY_COLUMNS, "Elev_deg", "L_aileron_deg", "R_aileron_deg",
                "L_m_wing_SF_deg", "R_m_wing_SF_deg", "L_m_wing_HL", "R_m_wing_HL", "L_tail_deg", "R_tail_deg"}
    if len(names) != len(set(names)) or not required <= set(names):
        raise ValueError(f"Sculptor组缺失或重复：{set(required)-set(names)}；{source}")
    return names


def verify_source_copy(config):
    shared = Path(config["root"])/"Sculptor_source"
    for path in Path(config["source"]).iterdir():
        if path.is_file() and path.suffix.lower() not in (".bat", ".def", ".log"):
            if not (shared/path.name).is_file():
                raise FileNotFoundError(f"缺少来源工作副本：{shared/path.name}")
            check_content(shared/path.name, path.read_bytes())


def group_values(config, row, names, de=0.0, da=0.0):
    body = config.get("fixed_body", {}) or {c: number(row[c], c) for c in BODY_COLUMNS}
    # 先基准机身，再变构，最后实际舵偏；每个算例重新载入原工程。
    values = {c: body[c] for c in BODY_COLUMNS}
    for name in names:
        if name in values or name in ("Elev_deg", "L_aileron_deg", "R_aileron_deg"):
            continue
        key = name[2:] if name.startswith(("L_", "R_")) else name
        values[name] = number(row.get(key, 0.0), name) if key in MORPH_COLUMNS else 0.0
    values.update(Elev_deg=de, L_aileron_deg=da, R_aileron_deg=-da)
    if set(values) != set(names):
        raise ValueError("Sculptor变形组覆盖不完整")
    return values


def make_samples(config):
    bounds = config["bounds"]
    sampled = config["sampled_columns"]
    rows = []
    for index, sample in enumerate([[0.0]*3, *latin_hypercube(bounds, config["samples"], config["seed"])]):
        values = dict(config.get("fixed_body", {}))
        values.update(zip(sampled, sample))
        rows.append({"序号": index, **values, "Elev_deg": 0.0, "aileron_deg": 0.0})
    return rows


def read_doe(config):
    columns = config["columns"]
    _, rows = read_table(config["doe"], ("序号", *columns, "Elev_deg", "aileron_deg"))
    expected = make_samples(config) if config["mode"] != "delta" else make_samples(load_config(config["source_root"]))
    fields = ("序号", *columns, "Elev_deg", "aileron_deg")
    if len(rows) != len(expected) or any(not same_value(r[c], e[c]) for r, e in zip(rows, expected) for c in fields):
        raise ValueError("DOE内容与已登记的范围/样本数/随机种子不一致，未混用旧样本")
    return rows


def shape_records(config, rows):
    root = Path(config["root"])
    names = source_groups(Path(config["source"]))
    prefix = Path(config["source_root"]).name if config["mode"] == "delta" else root.name
    shapes = []
    for row in rows:
        sid = integer(row["序号"], "DOE序号", allow_zero=True)
        base_name = f"{prefix}_{sid}"
        variants = VARIANTS if config["mode"] == "delta" else (("", 0.0, 0.0),)
        for tag, de, da in variants:
            name = base_name+("_"+tag if tag else "")
            folder = root/base_name/tag if tag else root/base_name
            if not folder.resolve().is_relative_to(root.resolve()):
                raise ValueError("几何目录越界")
            shapes.append(dict(id=sid, name=name, base_name=base_name, folder=folder,
                parameters=tuple(number(row[c], c) for c in config["columns"]),
                key=parameter_key(row[c] for c in config["columns"]),
                msh=folder/(name+".msh"), cas=folder/(name+".cas"),
                values=group_values(config, row, names, de, da), delta_e=de, delta_a=da))
    return shapes


def prepare_geometry(config, shapes, timeout):
    root, source = Path(config["root"]), Path(config["source"])
    shared = root/"Sculptor_source"
    shared.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix.lower() not in (".bat", ".def", ".log"):
            check_content(shared/path.name, path.read_bytes())
            if not (shared/path.name).exists():
                shutil.copy2(path, shared/path.name)
    mdf, template = only_file(source, ".mdf"), read_text(only_file(source, ".def"))
    executable = find_executable(None, "")
    expected_nodes = cas_nodes(mdf.with_suffix(".cas"))
    signature = batch.load_template(config["setup"])["signature"]
    for index, shape in enumerate(shapes, 1):
        folder, name = shape["folder"], shape["name"]
        folder.mkdir(parents=True, exist_ok=True)
        definition = make_def(template, mdf.name, shape["values"], "../"+shape["cas"].relative_to(root).as_posix()).encode("ascii")
        relative = os.path.relpath(shared, folder)
        bat = (f'@echo off\r\nsetlocal\r\ncd /d "%~dp0{relative}"\r\n'
               f'start "" /wait "{executable}" -d "%~dp0{name}.def"\r\nexit /b %errorlevel%\r\n').encode("ascii")
        for suffix, content in ((".def", definition), (".bat", bat)):
            check_content(folder/(name+suffix), content)
        log = folder/(name+".log")
        reused = shape["cas"].exists()
        if (reused and not log.is_file()) or (log.exists() and not reused):
            raise FileExistsError(f"已有不完整Sculptor现场，未覆盖：{folder}")
        write_content(folder/(name+".def"), definition)
        write_content(folder/(name+".bat"), bat)
        print(f"[几何 {index}/{len(shapes)}] {'核对复用' if reused else 'Sculptor变形'} {name}", flush=True)
        if not reused:
            run_bat(folder/(name+".bat"), timeout)
        if cas_nodes(shape["cas"]) != expected_nodes or not re.search(r"(?m)^Finished processing .*"+re.escape(name)+r"\.def\.\s*$", read_text(log)):
            raise RuntimeError(f"Sculptor节点数或正常结束记录不完整：{folder}")
        with TemporaryDirectory(prefix="ma37b_base_mesh_") as directory:
            buffer = io.StringIO()
            try:
                with contextlib.redirect_stdout(buffer):
                    converted = convert_one(shape["cas"], Path(directory), 0.001)
            except Exception:
                print(buffer.getvalue()[-2500:], flush=True)
                raise
            if batch.mesh_signature(converted) != signature:
                raise ValueError(f"网格拓扑与CBAERO设置不一致：{name}")
            write_content(shape["msh"], converted.read_bytes())
        print("  [通过] CAS/MSH、闭合拓扑、法向和分区编号；毫米转米", flush=True)


def flight_cases(config, shapes, trims=None):
    points = read_flight_points(config["flight_points"])
    cases, rows = {}, []
    for index, shape in enumerate(shapes, 1):
        if trims is None:
            sref, cref, bref = geometry_reference(shape["msh"])
            mass_kg, cg_m = shape_mass(config, shape)
            source_points = [dict(height_km=p["height"], mach=p["mach"], q_bar=p["q_kpa"]/100.0,
                q_kpa=p["q_kpa"], rho=p["rho"], sound_speed=p["sound"], sref=sref, cref=cref, bref=bref,
                cg_m=cg_m, mass_kg=mass_kg, load_factor=p.get("load_factor", 1.0), alphas=p["alphas"], betas=p["betas"]) for p in points]
        else:
            source_points = [dict(p, alphas=[p["alpha_deg"]], betas=[0.0]) for p in trims[shape["id"]]]
        current = []
        for point in source_points:
            for alpha, beta in product(point["alphas"], point["betas"]):
                case = {k: v for k, v in point.items() if k not in ("alphas", "betas")}
                case.update(case_id=str(len(rows)), alpha_deg=alpha, beta_deg=beta)
                current.append(case)
                rows.append([len(rows), *shape["parameters"], case["sref"], case["cref"], case["bref"], cg_text(case["cg_m"]),
                    case["height_km"], case["rho"], case["sound_speed"], case["mach"], case["q_kpa"],
                    alpha, beta, shape["delta_e"], shape["delta_a"]]+([case["mass_kg"], case.get("load_factor", 1.0)] if config.get("structure_config") else []))
        cases[shape["name"]] = current
        if index == 1 or index % 10 == 0 or index == len(shapes):
            print(f"[工况 {index}/{len(shapes)}] {shape['name']}；累计{len(rows)}行", flush=True)
    return rows, cases


def verified_shapes(config):
    shapes = shape_records(config, read_doe(config))
    for shape in shapes:
        path = shape["folder"]/(shape["name"]+".def")
        actual = re.findall(r"(?m)^\s*deform_by_group\s+(\S+)\s+(\S+)\s*$", read_text(path))
        values = {k: number(v, k) for k, v in actual}
        if len(values) != len(actual) or set(values) != set(shape["values"]) or any(not same_value(values[k], v) for k, v in shape["values"].items()):
            raise ValueError(f"DOE/控制量与DEF不一致：{path}")
        if not shape["msh"].is_file() or shape["msh"].stat().st_mtime_ns < shape["cas"].stat().st_mtime_ns:
            raise ValueError(f"网格缺失或早于CAS：{shape['msh']}")
    return shapes


def checked_conditions(config, shapes):
    columns = condition_headers(config)
    headers, rows = read_table(config["conditions"], columns)
    if headers != columns:
        raise ValueError("工况表字段或顺序不匹配")
    by_key = {(shape["key"], shape["delta_e"], shape["delta_a"]): shape for shape in shapes}
    grouped = {shape["name"]: [] for shape in shapes}
    seen = set()
    points = {(p["height"], p["mach"]): p for p in read_flight_points(config["flight_points"])}
    for row in rows:
        serial = integer(row["序号"], "工况序号", allow_zero=True)
        key = (parameter_key(row[c] for c in config["columns"]), number(row["Delta_e (deg)"], "Delta_e"), number(row["Delta_a (deg)"], "Delta_a"))
        if serial in seen or key not in by_key:
            raise ValueError(f"工况序号重复或参数/舵偏未匹配：{serial}")
        seen.add(serial)
        p = points.get((number(row["H (km)"], "H"), number(row["Ma"], "Ma")))
        mass_kg, cg_m = shape_mass(config, by_key[key])
        if config.get("structure_config") and (not same_value(row["Mass (kg)"], mass_kg) or not same_value(row["n_z"], p.get("load_factor", 1.0) if p else None)):
            raise ValueError(f"构型质量或载荷因子不一致：{serial}")
        if p is None or ast.literal_eval(str(row["CG"])) != tuple(cg_m):
            raise ValueError(f"工况未匹配高度/Ma或BASIC质心：{serial}")
        for column, expected in (("rho (kg/m3)", p["rho"]), ("a (m/s)", p["sound"]), ("Dynamic Pressure (kPa)", p["q_kpa"])):
            if not same_value(number(row[column], column), expected):
                raise ValueError(f"工况大气状态不一致：{serial}/{column}")
        case = dict(case_id=str(serial), height_km=p["height"], mach=p["mach"], rho=p["rho"], sound_speed=p["sound"],
            q_kpa=p["q_kpa"], q_bar=p["q_kpa"]/100, cg_m=cg_m, mass_kg=mass_kg, load_factor=p.get("load_factor", 1.0),
            alpha_deg=number(row["Alpha (deg)"], "Alpha"), beta_deg=number(row["Beta (deg)"], "Beta"))
        for k, c in (("sref", "Sref (m2)"), ("cref", "Cref (m)"), ("bref", "Bref (m)")):
            case[k] = number(row[c], c, positive=True)
        grouped[by_key[key]["name"]].append(case)
    if seen != set(range(len(rows))) or any(not v for v in grouped.values()):
        raise ValueError("工况序号不连续或缺少外形")
    return rows, grouped


def collect_results(config, shapes, cases):
    root = Path(config["root"])
    records = load_completion_records(root)
    results, trims = {}, {}
    for index, shape in enumerate(shapes, 1):
        grouped = {}
        for case in cases[shape["name"]]:
            grouped.setdefault((case["height_km"], case["mach"]), []).append(case)
        for (height, mach), group in grouped.items():
            tag = project_tag(height, mach)
            path = shape["folder"]/"CBAERO"/tag/(shape["name"]+"_"+tag+".cbaero")
            relative = path.relative_to(root).as_posix()
            record = records.get(relative)
            if not record or record.get("state") != "OUTPUT_CHECKS_PASSED":
                raise ValueError(f"项目尚未通过原生求解检查，请先运行run_cbaero_batch.bat：{relative}")
            if config.get('structure_method') == 'sculptor_cubic_body_map' and mach == .6:
                setup = path.with_suffix('.stp').read_text(encoding='ascii')
                log_path = Path(record.get('solver_log', ''))
                if not log_path.is_absolute():
                    log_path = root/log_path
                native_log = log_path.read_text(encoding='utf-8', errors='replace')
                if not re.search(r'LowSpeedMethod:\s*2\b', setup):
                    raise ValueError(f'Ma0.6基准/舵效必须先用Low AR，不能沿用全攻角Fast Panel结果：{path}')
                if not re.search(r'Low\s+AR\s+Solve', native_log, re.I):
                    raise ValueError(f'Ma0.6来源缺少Low AR原生日志证据：{log_path}')
            values = extract_project(path, shape, group, record)
            if config["mode"] == "delta":
                alpha, note = group[0]["alpha_deg"], "沿用零舵偏n_z升力平衡点；非舵偏后重新配平"
            else:
                alpha, note = calculate_alpha_trim(group, values, group[0]["mass_kg"], group[0].get("load_factor", 1.0))
            trims[shape["id"], height, mach] = alpha
            for case in group:
                serial = int(case["case_id"])
                results[serial] = [alpha, *values[serial], shape["id"], path.stem, SUCCESS, note]
        print(f"[提取 {index}/{len(shapes)}] {shape['name']}：{len(cases[shape['name']])}工况通过", flush=True)
    return results, trims


def write_extraction_book(output, sheets, sources, replace_managed=False):
    """仅更新有本流程提取记录的结果表，新表完整回读后原子替换。"""
    output = Path(output).resolve()
    reject_input_overwrite(output, sources)
    if not output.exists() or book_matches(output, sheets):
        write_book(output, sheets, sources)
        return
    if not replace_managed:
        raise FileExistsError(f"已有提取输出内容不同，未覆盖；更新本流程结果请加--replace-managed：{output}")
    record = output.with_name("extraction_summary.json")
    previous = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    if (previous.get("stage") != STAGE or previous.get("state") != "EXTRACTED"
            or Path(previous.get("output", "")).resolve() != output):
        raise FileExistsError(f"输出缺少匹配的本流程提取记录，未覆盖：{output}")
    original = output.read_bytes()
    with TemporaryDirectory(dir=output.parent, prefix=".ma37b_extract_") as directory:
        prepared = Path(directory)/output.name
        write_book(prepared, sheets, sources, template=output)
        if not output.exists() or output.read_bytes() != original:
            raise RuntimeError("导出期间原输出发生变化，未替换")
        prepared.replace(output)
    print(f"[更新] 本流程提取结果已替换：{output}", flush=True)


def extract(root, replace_managed=False):
    config = load_config(root)
    shapes = verified_shapes(config)
    source_rows, cases = checked_conditions(config, shapes)
    results, trims = collect_results(config, shapes, cases)
    output = Path(root)/"results_analysis"/(Path(root).name+"_coefficients.xlsx")
    rows = [[*(r[c] for c in condition_headers(config)), *results[int(r["序号"])]] for r in source_rows]
    mass_note = "逐构型结构BDF材料自重kg/BASIC质心m；见各行Mass (kg)/CG与结构质量摘要" if config.get("structure_config") else f"{config['mass_kg']!r}kg；BASIC {config['cg_basic_m']!r}m"
    notes = [["状态", "COMPLETED"], ["质量/质心", mass_note],
        ["参数", ", ".join(config["columns"])], ["alpha_trim", "β=0、零舵偏L=n_z*mg；逐构型质量及工况载荷因子，分段线性插值不外推；仅升力平衡，不是俯仰力矩配平"],
        ["系数", "CL/CD/CS及CFx/CFy/CFz/CMx/CMy/CMz均为原生Totl；力矩已关于本表CG，不重复迁移"],
        ["读取依据", "逐项目重新检查正常完成记录、日志、当前stackdump、ADB、输入/网格/工况、有限系数及文件稳定性"],
        ["工程边界", "沿用各项目当前CBAERO方法；Ma0.6低速方法及尾迹/Kutta设置、侧滑响应和负CD等需复核；提取完成不表示工程精度验收"]]
    write_extraction_book(output, [dict(name="Sheet1", headers=[*condition_headers(config), *EXTRA_HEADERS], rows=rows),
                       dict(name="提取说明", headers=["项目", "说明"], rows=notes, widths=[28, 145], wrapText=True)],
               (Path(config["doe"]), Path(config["conditions"])), replace_managed)
    summary = dict(stage=STAGE, state="EXTRACTED", rows=len(rows), shape_count=len(shapes), output=str(output),
                   missing_trim_groups=sum(a is None for a in trims.values()), mass_kg=config["mass_kg"], cg_basic_m=config["cg_basic_m"])
    if config.get("structure_config"):
        masses = [shape_mass(config, s)[0] for s in shapes]
        summary.update(mass_kg=None, cg_basic_m=None, mass_range_kg=[min(masses), max(masses)], mass_definition="per_shape_structural_material_self_weight")
    batch.atomic_write(Path(root)/"results_analysis/extraction_summary.json", json_bytes(summary))
    record_stage(root, "基准构型系数提取", [f"状态：EXTRACTED；{len(rows)}行；输出：{output}",
        f"{mass_note}；无唯一升力平衡点{summary['missing_trim_groups']}组，不外推",
        "仅读取现有原生结果；未启动求解器，原CBAERO完成记录不改写"])
    description(Path(root), "extraction_summary.json记录提取覆盖及升力平衡空值；同名_coefficients.xlsx为原生9项Totl系数与alpha_trim。")
    print(f"[完成] {len(rows)}行已提取：{output}", flush=True)
    return output


def trimmed_points(config):
    shapes = verified_shapes(config)
    originals, cases = checked_conditions(config, shapes)
    path = Path(config["root"])/"results_analysis"/(Path(config["root"]).name+"_coefficients.xlsx")
    _, extracted = read_table(path, (*condition_headers(config), *EXTRA_HEADERS))
    by_serial = {integer(r["序号"], "提取序号", allow_zero=True): r for r in extracted}
    if len(by_serial) != len(extracted) or set(by_serial) != set(range(len(originals))):
        raise ValueError("提取表未完整覆盖零舵偏工况或序号重复")
    for source in originals:
        row = by_serial[int(source["序号"])]
        if row["提取状态"] != SUCCESS or any(not same_value(row[c], source[c]) for c in condition_headers(config)):
            raise ValueError("零舵偏提取表状态、参数或工况不一致，请重新提取")
    result = {}
    for shape in shapes:
        groups = {}
        for case in cases[shape["name"]]:
            groups.setdefault((case["height_km"], case["mach"]), []).append(case)
        result[shape["id"]] = []
        for group in groups.values():
            values = {int(c["case_id"]): (number(by_serial[int(c["case_id"])]["CL"], "CL"),) for c in group}
            alpha, note = calculate_alpha_trim(group, values, group[0]["mass_kg"], group[0].get("load_factor", 1.0))
            if alpha is None or any(not same_value(by_serial[int(c["case_id"])]["alpha_trim"], alpha) for c in group):
                raise ValueError(f"外形{shape['id']} / Ma{group[0]['mach']}无可复现的升力平衡攻角：{note}")
            result[shape["id"]].append(dict(group[0], alpha_deg=alpha, beta_deg=0.0))
    return result


def description(root, line):
    target = root/"results_analysis/文件说明.txt"
    previous = target.read_text(encoding="utf-8") if target.exists() else ""
    prefix = "基准优化流程："
    lines = [s for s in previous.splitlines() if not s.startswith(prefix)]
    batch.atomic_write(target, ("\n".join([*lines, prefix+line])+"\n").encode("utf-8"))


def launcher(arguments):
    runner = Path(__file__).resolve()
    return ("\r\n".join(["@echo off", "chcp 65001 >nul", "setlocal",
        f'set "pyExe={sys.executable}"', f'"%pyExe%" -B -X utf8 "{runner}" {arguments}',
        'set "exitCode=%errorlevel%"', "echo.", 'if not "%exitCode%"=="0" echo 执行失败，错误码：%exitCode%',
        'if /i not "%~1"=="--no-pause" pause', "exit /b %exitCode%", ""])).encode("utf-8")


def write_launchers(root, source_root=None):
    root.mkdir(parents=True, exist_ok=True)
    solver = Path(__file__).resolve().with_name("batch_max37b_cbaero.py")
    solve = ("\r\n".join(["@echo off", "chcp 65001 >nul", "setlocal",
        f'"{sys.executable}" -B -X utf8 "{solver}" --root "%~dp0." --resume --solver-mode auto --run',
        'set "exitCode=%errorlevel%"', 'if not "%exitCode%"=="0" echo 求解停止，错误码：%exitCode%',
        'if /i not "%~1"=="--no-pause" pause', "exit /b %exitCode%", ""])).encode("utf-8")
    write_content(root/"run_cbaero_batch.bat", solve)
    write_content(root/"run_extract_coef.bat", launcher('extract --root "%~dp0." --replace-managed'))
    if source_root is None:
        write_content(root/"run_prepare_delta.bat", launcher('prepare-delta --root "%~dp0."'))
    else:
        write_content(root/"run_prepare_delta.bat", launcher(f'prepare-delta --root "{source_root}"'))


def base_config(root, source, samples, seed, mass, cg, mode="base", baseline=None):
    root, source = Path(root).resolve(), Path(source).resolve()
    if root == source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("输出不能与原始Sculptor工程互相包含")
    source_groups(source)  # 在写入任何结果之前验证全部必需组。
    bounds = BODY_BOUNDS if mode == "base" else read_ranges(DATA_DIR/"MAX37B_sculptor_param.xlsx")
    sampled = list(BODY_COLUMNS if mode == "base" else MORPH_COLUMNS)
    fixed = {} if baseline is None else {c: number(baseline[c], c) for c in BODY_COLUMNS}
    return dict(stage=STAGE, mode=mode, root=str(root), source=str(source), samples=samples, seed=seed,
        sampled_columns=sampled, columns=sampled if mode == "base" else [*BODY_COLUMNS, *MORPH_COLUMNS],
        bounds=[list(b) for b in bounds], fixed_body=fixed,
        baseline_case=None if baseline is None else int(baseline["序号"]),
        mass_kg=number(mass, "统一质量kg", positive=True), cg_basic_m=[number(v, "BASIC质心m") for v in cg],
        doe=str(DATA_DIR/(root.name+".xlsx")), conditions=str(DATA_DIR/(root.name+"_conditions.xlsx")),
        flight_points=str(DATA_DIR/"MAX37B工况信息.xlsx"), setup=str(DEFAULT_SETUP))


def prepare(config, timeout=600):
    root = Path(config["root"])
    source_groups(Path(config["source"]))
    batch.load_template(config["setup"])
    if not isinstance(config["samples"], int) or config["samples"] < 1:
        raise ValueError("LHS样本数必须为正整数")
    if (not config.get("structure_config") and len(config["cg_basic_m"]) != 3) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("BASIC质心需要3个坐标，超时必须为正")
    config_path = root/"workflow_config.json"
    check_content(config_path, json_bytes(config))
    trims = trimmed_points(load_config(config["source_root"])) if config["mode"] == "delta" else None
    if config["mode"] == "delta":
        verify_source_copy(load_config(config["source_root"]))
    # 舵偏准备必须在零舵偏全部提取且有唯一alpha_trim后，才开始写入。
    root.mkdir(parents=True, exist_ok=True)
    write_content(config_path, json_bytes(config))
    if config["mode"] != "delta":
        rows = make_samples(config)
        columns = ("序号", *config["columns"], "Elev_deg", "aileron_deg")
        notes = [["采样", f"{config['samples']}个LHS，另保留0号原始参考；seed={config['seed']}"],
            ["参数单位", "Sculptor原生毫米位移增量，符号按VOL定义，不是绝对几何尺寸"],
            ["范围", str(dict(zip(config["sampled_columns"], config["bounds"])))],
            ["固定基准", str(config["fixed_body"])], ["来源工程", config["source"]]]
        write_book(Path(config["doe"]), [dict(name="Sheet1", headers=list(columns), rows=[[r[c] for c in columns] for r in rows]),
            dict(name="采样说明", headers=["项目", "说明"], rows=notes, widths=[25, 125], wrapText=True)], (only_file(Path(config["source"]), ".vol"),))
    shapes = shape_records(config, read_doe(config))
    record_stage(root, "基准构型准备", [f"状态：PREPARING；{len(shapes)}个几何；入口：{Path(__file__).resolve()}",
        f"来源Sculptor：{config['source']}；mode={config['mode']}；DOE：{config['doe']}",
        "只运行Sculptor准备几何及CBAERO文本；不启动CBAERO"])
    prepare_geometry(config, shapes, timeout)
    if config.get("structure_config") and config["mode"] != "delta":
        batch.atomic_write(root/"results_analysis/workflow_summary.json", json_bytes(dict(stage=STAGE,state="PREPARING_STRUCTURES",shape_count=len(shapes),solver_started=False)))
        from concurrent.futures import ProcessPoolExecutor, as_completed
        if config.get('structure_method') == 'sculptor_cubic_body_map':
            from ma37b_body_structure import prepare_body_mass as build_mass
            mass_options = config
        else:
            from ma37b_structure_mass import build_mass
            mass_options = config['structure_config']
        with ProcessPoolExecutor(max_workers=config.get('structure_workers', 1)) as pool:
            futures = {pool.submit(build_mass, shape, mass_options): shape for shape in shapes}
            failures = []
            for index, future in enumerate(as_completed(futures), 1):
                try:
                    state = future.result()
                    print(f"[结构 {index}/{len(shapes)}] {state['shape']}；mass={state['mass_kg']:.9f}kg；CG={state['cg_m']}", flush=True)
                except Exception as error:
                    shape = futures[future]
                    failures.append(dict(id=shape['id'],shape=shape['name'],error=str(error)))
                    print(f"[结构失败 {index}/{len(shapes)}] {shape['name']}：{error}",flush=True)
        if failures:
            batch.atomic_write(root/'results_analysis/workflow_summary.json', json_bytes(dict(stage=STAGE,state='STRUCTURE_PREPARATION_FAILED',failed_shapes=failures,solver_started=False)))
            raise ValueError(f"{len(failures)}个构型结构准备未通过，见results_analysis/workflow_summary.json；未生成气动工况")
    rows, cases = flight_cases(config, shapes, trims)
    plans = []
    for shape in shapes:
        groups = {}
        for case in cases[shape["name"]]:
            groups.setdefault((case["height_km"], case["mach"]), []).append(case)
        for (height, mach), group in groups.items():
            tag = project_tag(height, mach)
            template = DEFAULT_ROOT/(DEFAULT_ROOT.name+"_0")/"CBAERO"/tag/(DEFAULT_ROOT.name+"_0_"+tag+".cbaero")
            template = Path(config.get("templates_by_mach", {}).get(str(mach), template))
            plans.extend(plan_projects([shape], {shape["name"]: group}, template))
    for index, plan in enumerate(plans, 1):
        write_project(plan)
        if index == 1 or index % 25 == 0 or index == len(plans):
            print(f"[项目 {index}/{len(plans)}] {plan['input'].stem}", flush=True)
    write_book(Path(config["conditions"]), [dict(name="Sheet1", headers=list(condition_headers(config)), rows=rows,
        widths=[8, *([18]*len(config["columns"])), 18, 18, 18, 85, 13, 20, 18, 12, 25, 21, 18, 19, 19],
        numberFormats=(["0", *(["0.000000"]*len(config["columns"])), "0.000000", "0.000000", "0.000000", "@", "0", "0.000000000", "0.000000", "0.0#", "0.000000", "0.0#", "0.0#", "0.0#", "0.0#", "0.000000", "0.00"] if config.get("structure_config") else None))],
        (Path(config["doe"]), Path(config["flight_points"])))
    if batch.main(["--root", str(root), "--setup-template", config["setup"], "--prepare-only", "--resume"]):
        raise RuntimeError("CBAERO文本配置初始化失败；未启动求解")
    write_launchers(root, Path(config["source_root"]) if config["mode"] == "delta" else None)
    summary = dict(stage=STAGE, state="PREPARED_NOT_RUN", mode=config["mode"], shape_count=len(shapes),
        project_count=len(plans), case_count=len(rows), mass_kg=config["mass_kg"], cg_basic_m=config["cg_basic_m"],
        conditions=config["conditions"], doe=config["doe"], solver_started=False)
    batch.atomic_write(root/"results_analysis/workflow_summary.json", json_bytes(summary))
    record_stage(root, "基准构型准备", [f"最终采用父级：{root}；状态：PREPARED_NOT_RUN；{len(shapes)}几何/{len(plans)}项目/{len(rows)}工况",
        f"入口：{Path(__file__).resolve()}；mode={config['mode']}；DOE：{config['doe']}；工况表：{config['conditions']}",
        f"来源：{config['source']} -> 独立加载Sculptor原工程；{config['flight_points']} -> H/Ma/角度及US1976；{config['setup']} -> 同拓扑STP设置",
        f"质量/质心来源：逐构型structure/results_analysis/mass_properties.json（配置启用structure_config时）；历史流程否则采用登记统一值",
        "机身参数先执行，翼/尾变构其次，舵偏最后；非本次参数组全部显式置0，包括LElev示例；不累加前一外形变形",
        "Sref/Cref/Bref逐零舵偏MSH计算主翼分区6/7/9/10/11/13；舵偏沿用自身零舵偏参考量；MSH米、scale=1；CG为该构型登记的BASIC力矩参考点",
        "源零舵偏各Ma主控/设置沿用既有方法及容差；Ma0.6 Low AR侧滑/负CD等已知限制未在本轮修复；准备不表示工程精度验证",
        "Sculptor_source为本任务工作副本；编号目录为独立几何；各CBAERO/H...目录为独立求解；results_analysis为状态与提取数据",
        "求解由用户点击run_cbaero_batch.bat；完成后run_extract_coef.bat；其它历史DOE/求解/结构任务本次未参与"])
    description(root, "../workflow_config.json为输入配置；workflow_summary.json为本阶段准备状态；analysis_summary.json为CBAERO记录；本次未启动求解。")
    print(f"[完成] PREPARED_NOT_RUN：{len(shapes)}几何、{len(plans)}项目、{len(rows)}工况；{root}", flush=True)
    return summary


def prepare_delta(source_root, timeout=600):
    source_config = load_config(source_root)
    if source_config["mode"] == "delta":
        raise ValueError("prepare-delta需要零舵偏根目录")
    config = dict(source_config, mode="delta", root=str(Path(source_root).with_name(Path(source_root).name+"_Delta")),
        source_root=str(Path(source_root).resolve()), conditions=str(DATA_DIR/(Path(source_root).name+"_Delta_conditions.xlsx")))
    return prepare(config, timeout)


def pending_delta(root):
    delta = root.with_name(root.name+"_Delta")
    write_launchers(delta, root)
    record_stage(delta, "基准构型舵偏等待", ["状态：WAITING_ZERO_DEFLECTION_RESULTS；尚未生成舵偏工况或CBAERO项目",
        f"依赖：{root}/results_analysis/{root.name}_coefficients.xlsx；必须完成原生求解、提取及唯一alpha_trim检查",
        "依次：零舵偏run_cbaero_batch.bat -> run_extract_coef.bat -> 本目录run_prepare_delta.bat -> 舵偏求解/提取",
        "预定三舵偏：De=-15/+15deg、差动Da=左+10右-10deg；均在各外形各Ma的alpha_trim、beta=0处计算"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "extract", "prepare-delta", "prepare-morph"))
    parser.add_argument("--root", type=Path, default=DEFAULT_BASE, help="prepare为输出根目录；其余为已准备的来源根目录")
    parser.add_argument("--replace-managed", action="store_true", help="extract：仅更新有匹配提取记录的同名结果表，新表回读后原子替换")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--samples", type=int, default=60, help="不含0号参考的LHS样本数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mass-kg", type=float, default=DEFAULT_MASS_KG)
    parser.add_argument("--cg", type=float, nargs=3, default=DEFAULT_CG_M)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--structure-config", type=Path, help="当前结构材料/厚度/截面配置；新基准流程由prepare_ma37b_new_baseline.py调用")
    parser.add_argument("--baseline-case", type=int, help="prepare-morph：优化选定的基准DOE序号")
    parser.add_argument("--morph-root", type=Path, default=DATA_DIR/"MA37B_DOE_Morph")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        root = args.root.resolve()
        if args.action == "prepare":
            config = base_config(root, args.source, args.samples, args.seed, args.mass_kg, args.cg)
            if args.structure_config:
                config["structure_config"] = str(args.structure_config.resolve())
            prepare(config, args.timeout)
            pending_delta(root)
        elif args.action == "extract":
            extract(root, args.replace_managed)
        elif args.action == "prepare-delta":
            prepare_delta(root, args.timeout)
        else:
            source = load_config(root)
            if source["mode"] != "base" or args.baseline_case is None:
                raise ValueError("prepare-morph必须指定基准优化根目录和--baseline-case N；不自动选择所谓最优外形")
            rows = read_doe(source)
            selected = next((r for r in rows if r["序号"] == args.baseline_case), None)
            if selected is None:
                raise ValueError("选定的基准DOE序号不存在")
            if args.morph_root.resolve().is_relative_to(root) or root.is_relative_to(args.morph_root.resolve()):
                raise ValueError("后续变构输出必须使用与基准DOE独立的目录")
            verify_source_copy(source)
            mass, cg = shape_mass(source, {"id": int(selected["序号"])})
            config = base_config(args.morph_root, source["source"], args.samples, args.seed,
                mass, cg, mode="morph", baseline=selected)
            config["flight_points"] = source["flight_points"]
            if source.get("templates_by_mach"):
                config["templates_by_mach"] = source["templates_by_mach"]
            prepare(config, args.timeout)
            pending_delta(Path(config["root"]))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"[错误] 基准构型流程停止：{exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
