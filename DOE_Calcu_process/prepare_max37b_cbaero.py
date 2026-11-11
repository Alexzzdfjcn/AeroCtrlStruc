#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从17列工况总表准备逐外形、多工况 CBAERO 输入；不启动计算程序。"""
import argparse
import ast
import filecmp
import importlib.util
import math
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile

from max37b_common import (DATA_DIR, DEFAULT_DOE, DEFAULT_ROOT, PROJECT_DIR, MORPH_COLUMNS,
                          OUTPUT_HEADERS, integer, number, parameter_key, read_shapes,
                          read_table, record_stage)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from Nastran.wide_mach_atmosphere import atmosphere


def existing_cbaero_functions():
    source = DATA_DIR / "CBAERO" / "x37b_cbaero.py"
    spec = importlib.util.spec_from_file_location("max37b_cbaero_reference", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.group_cases, module.render


def read_conditions(workbook, shapes):
    headers, rows = read_table(workbook, OUTPUT_HEADERS)
    if headers != OUTPUT_HEADERS:
        raise ValueError("计算工况表必须使用约定的17列及列顺序")
    lookup = {shape["key"]: shape for shape in shapes}
    grouped = {shape["name"]: [] for shape in shapes}
    identities, atmosphere_cache = set(), {}
    for row in rows:
        serial = integer(row["序号"], "工况序号", allow_zero=True)
        if serial in identities:
            raise ValueError(f"工况序号重复：{serial}")
        identities.add(serial)
        key = parameter_key(row[column] for column in MORPH_COLUMNS)
        if key not in lookup:
            raise ValueError(f"工况 {serial} 的三参数未唯一匹配原始 DOE")
        shape = lookup[key]
        height, mach = number(row["H (km)"], "H(km)"), number(row["Ma"], "Ma", positive=True)
        cg = ast.literal_eval(str(row["CG"]))
        if not isinstance(cg, (tuple, list)) or len(cg) != 3 or any(number(value, "CG") != 0 for value in cg):
            raise ValueError(f"工况 {serial} 的 CG 必须为已约定的共同原点 (0,0,0)")
        de, da = (number(row[column], column) for column in ("Delta_e (deg)", "Delta_a (deg)"))
        if de != shape["delta_e"] or da != shape["delta_a"]:
            raise ValueError(f"工况 {serial} 的舵偏与外形网格不匹配")
        state_key = (height, mach)
        if state_key not in atmosphere_cache:
            atmosphere_cache[state_key] = atmosphere(height * 1000.0)
        state = atmosphere_cache[state_key]
        rho, sound, q_kpa = (number(row[column], column, positive=True)
                            for column in ("rho (kg/m3)", "a (m/s)", "Dynamic Pressure (kPa)"))
        expected_q = 0.5 * state["density_kg_m3"] * (mach * state["speed_of_sound_m_s"])**2 / 1000.0
        for label, actual, expected in (("rho", rho, state["density_kg_m3"]), ("a", sound, state["speed_of_sound_m_s"]), ("q", q_kpa, expected_q)):
            if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"工况 {serial} 的 {label} 与位势高度 US1976 状态不一致")
        case = dict(case_id=str(serial), source_row=serial+2, mach=mach, q_kpa=q_kpa, q_bar=q_kpa/100.0,
                    height_km=height, rho=rho, sound_speed=sound, cg_m=[0.0, 0.0, 0.0],
                    alpha_deg=number(row["Alpha (deg)"], "Alpha"), beta_deg=number(row["Beta (deg)"], "Beta"))
        for field, column in (("sref", "Sref (m2)"), ("cref", "Cref (m)"), ("bref", "Bref (m)")):
            case[field] = number(row[column], column, positive=True)
        grouped[shape["name"]].append(case)
    if identities != set(range(len(rows))):
        raise ValueError("计算工况序号必须从0连续编号")
    missing = [name for name, cases in grouped.items() if not cases]
    if missing:
        raise ValueError(f"计算工况表缺少外形：{missing}")
    return grouped


def project_tag(height, mach):
    return "H" + format(height, ".12g").replace(".", "p") + "km_Ma" + format(mach, ".12g").replace(".", "p")


def plan_projects(shapes, cases_by_shape, template):
    group_cases, render = existing_cbaero_functions()
    text = Path(template).read_text(encoding="utf-8-sig")
    scale = re.search(r"(?m)^scale\s*=\s*(\S+)", text)
    file_type = re.search(r"(?m)^FileType\s*=\s*(\S+)", text)
    if not scale or number(scale[1], "CBAERO scale") != 1 or not file_type or file_type[1].lower() != "fast":
        raise ValueError("CBAERO 模板必须使用 FileType=fast、scale=1，配合米制 MSH")
    plans, targets = [], set()
    for shape in shapes:
        cases = cases_by_shape[shape["name"]]
        identities = {(case["height_km"], case["mach"], case["q_bar"], case["alpha_deg"], case["beta_deg"]) for case in cases}
        if len(identities) != len(cases):
            raise ValueError(f"{shape['name']} 的工况重复")
        refs = {(case["sref"], case["cref"], case["bref"]) for case in cases}
        if len(refs) != 1:
            raise ValueError(f"{shape['name']} 的参考量在工况行间不一致")
        try:
            projects = group_cases(cases)
        except ValueError as exc:
            raise ValueError(f"{shape['name']}：{exc}") from exc
        for project in projects:
            first = project["cases"][0]
            tag = project_tag(first["height_km"], first["mach"])
            name = shape["name"] + "_" + tag
            folder = shape["folder"] / "CBAERO" / tag
            if shape["folder"] not in folder.resolve().parents or folder in targets:
                raise ValueError(f"项目路径越界或命名重复：{folder}")
            targets.add(folder)
            content = render(text, project).replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii")
            inputfile, meshfile = folder / (name + ".cbaero"), folder / (name + ".msh")
            reused = False
            if folder.exists():
                if not folder.is_dir() or not inputfile.is_file() or not meshfile.is_file():
                    raise FileExistsError(f"项目输入不完整，未覆盖：{folder}")
                if inputfile.read_bytes() != content or not filecmp.cmp(shape["msh"], meshfile, shallow=False):
                    raise FileExistsError(f"已有 CBAERO 输入与本次不同，未覆盖：{folder}")
                reused = True
            plans.append(dict(folder=folder, input=inputfile, mesh=meshfile, content=content,
                              source_mesh=shape["msh"], case_count=len(project["cases"]), reused=reused))
    return plans


def write_project(plan):
    if plan["reused"]:
        return
    folder = plan["folder"]
    folder.mkdir(parents=True, exist_ok=False)
    temporaries = []
    try:
        for _ in range(2):
            with NamedTemporaryFile(dir=folder, prefix=".cbaero_input_", suffix=".tmp", delete=False) as stream:
                temporaries.append(Path(stream.name))
        temporaries[0].write_bytes(plan["content"])
        shutil.copyfile(plan["source_mesh"], temporaries[1])
        if not filecmp.cmp(plan["source_mesh"], temporaries[1], shallow=False):
            raise RuntimeError(f"MSH 复制检查失败：{folder}")
        temporaries[0].replace(plan["input"])
        temporaries[1].replace(plan["mesh"])
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()


def prepare(root=DEFAULT_ROOT, doe=DEFAULT_DOE, workbook=DATA_DIR / "MAX37B计算工况.xlsx",
            template=DATA_DIR / "CBAERO" / "template" / "template.cbaero"):
    root, doe, workbook, template = (Path(path).resolve() for path in (root, doe, workbook, template))
    shapes = read_shapes(doe, root)
    cases_by_shape = read_conditions(workbook, shapes)
    plans = plan_projects(shapes, cases_by_shape, template)  # 先检查全部冲突再写入。
    for position, plan in enumerate(plans, 1):
        write_project(plan)
        print(f"[{position}/{len(plans)}] {'复用' if plan['reused'] else '生成'} {plan['folder']}；{plan['case_count']} 个工况", flush=True)
    case_count = sum(plan["case_count"] for plan in plans)
    record_stage(root, "CBAERO输入", [f"状态：PREPARED_INPUTS；{len(shapes)} 个外形、{len(plans)} 个项目、{case_count} 个工况",
        f"工况表：{workbook}；模板：{template}",
        "每个外形/CBAERO/H高度km_Ma马赫数/ 仅放同名 .cbaero 与 .msh；MSH 来自该变形外形，scale=1",
        "按高度/Mach/对应动压/参考量分组；攻角与侧滑角列表升序去重且组合完整；kPa/100 转 bar",
        "本阶段只准备输入，未启动 CBSETUP 或 CBAERO；不覆盖已有不同输入或计算结果"])
    print(f"[完成] {len(plans)} 个 CBAERO 项目，覆盖 {case_count} 个工况；本次未运行气动计算。", flush=True)
    return len(plans), case_count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--doe", type=Path, default=DEFAULT_DOE)
    parser.add_argument("--workbook", type=Path, default=DATA_DIR / "MAX37B计算工况.xlsx")
    parser.add_argument("--template", type=Path, default=DATA_DIR / "CBAERO" / "template" / "template.cbaero")
    args = parser.parse_args(argv)
    try:
        prepare(args.root, args.doe, args.workbook, args.template)
    except Exception as exc:
        print(f"[错误] CBAERO 输入准备失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
