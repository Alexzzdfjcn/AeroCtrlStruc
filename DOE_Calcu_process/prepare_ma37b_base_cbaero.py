#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""准备编号0基准的五组 CBAERO 输入及启动 BAT；本入口不启动求解器。"""
import argparse
import filecmp
from itertools import product
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

from cas2msh import convert_one
from generate_max37b_conditions import geometry_reference, read_flight_points
from max37b_common import DATA_DIR, DEFAULT_ROOT, record_stage
from prepare_max37b_cbaero import plan_projects, write_project
from batch_max37b_cbaero import load_template, mesh_signature

DEFAULT_BASE = DEFAULT_ROOT / (DEFAULT_ROOT.name + "_0")
DEFAULT_CONDITIONS = DATA_DIR / "MAX37B工况信息.xlsx"
DEFAULT_TEMPLATE = DATA_DIR / "CBAERO" / "template" / "template.cbaero"
DEFAULT_SETUP = DATA_DIR / "CBAERO" / "Batch_test" / "test_1" / "test_1.stp"


def check_content(path, content):
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise FileExistsError(f"已有文件与本次内容不同，未覆盖：{path}")
        return True
    return False


def write_content(path, content):
    if check_content(path, content):
        return
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".base_input_", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        if temporary.read_bytes() != content:
            raise RuntimeError(f"临时文件回读失败：{path}")
        # 写入前再次核对，避免覆盖期间出现的不同内容。
        if not check_content(path, content):
            temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def launcher_content(setup_template):
    runner = Path(__file__).resolve().with_name("batch_max37b_cbaero.py")
    if not runner.is_file():
        raise FileNotFoundError(f"缺少批处理入口：{runner}")
    lines = [
        "@echo off", "chcp 65001 >nul", "setlocal",
        f'set "pyExe={Path(sys.executable).resolve()}"',
        f'set "runner={runner}"',
        'set "projectRoot=%~dp0."',
        f'set "setupTemplate={setup_template}"',
        "",
        "REM 只处理本基准目录的五个项目；已完成项目重新验收后复用。",
        '"%pyExe%" -B -X utf8 "%runner%" --root "%projectRoot%" --setup-template "%setupTemplate%" --resume --solver-mode auto --run',
        'set "exitCode=%errorlevel%"', "echo.",
        'if "%exitCode%"=="0" (echo 基准构型批处理完成。) else (echo 基准构型批处理失败，错误码：%exitCode%)',
        "echo 按任意键退出...", "pause >nul", "exit /b %exitCode%",
    ]
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def baseline_cases(points, references):
    sref, cref, bref = references
    cases = []
    for point in points:
        for alpha, beta in product(point["alphas"], point["betas"]):
            cases.append(dict(case_id=str(len(cases)), height_km=point["height"],
                              mach=point["mach"], q_kpa=point["q_kpa"], q_bar=point["q_kpa"] / 100.0,
                              rho=point["rho"], sound_speed=point["sound"], cg_m=[0.0, 0.0, 0.0],
                              alpha_deg=alpha, beta_deg=beta, sref=sref, cref=cref, bref=bref))
    return cases


def prepare(base_dir=DEFAULT_BASE, conditions=DEFAULT_CONDITIONS,
            template=DEFAULT_TEMPLATE, setup_template=DEFAULT_SETUP):
    base_dir, conditions, template, setup_template = (
        Path(path).resolve() for path in (base_dir, conditions, template, setup_template))
    if not base_dir.is_dir():
        raise FileNotFoundError(f"基准构型目录不存在：{base_dir}")
    name = base_dir.name
    cas, mesh = (base_dir / (name + suffix) for suffix in (".cas", ".msh"))
    if not cas.is_file():
        raise FileNotFoundError(f"缺少基准 CAS：{cas}")
    points = read_flight_points(conditions)
    if len(points) != 5 or len({point["mach"] for point in points}) != 5:
        raise ValueError("基准构型要求工况信息表包含五组不同 Ma 的高度/Mach 配对")
    setup = load_template(setup_template)
    bat = base_dir / "run_base_cbaero_batch.bat"
    bat_content = launcher_content(setup_template)
    check_content(bat, bat_content)

    # 复用原转换器，在自动清理目录生成校验副本；原有 MSH 相同则保留。
    with TemporaryDirectory(prefix="max37b_base_prepare_") as temporary:
        staging = Path(temporary)
        print("[网格] 核对基准 CAS，坐标按 0.001 从毫米转换为米", flush=True)
        converted = convert_one(cas, staging, 0.001)
        mesh_content = converted.read_bytes()
        reused_mesh = check_content(mesh, mesh_content)
        if mesh_signature(converted) != setup["signature"]:
            raise ValueError(f"基准网格拓扑与设置模板不一致：{setup_template}")
        references = geometry_reference(converted)
        print("[参考量] Sref={:.12g} m2，Cref={:.12g} m，Bref={:.12g} m".format(*references), flush=True)
        cases = baseline_cases(points, references)
        # 沿用 DOE 的分组、渲染及 scale=1 校验，先规划到临时路径。
        shape = dict(name=name, folder=staging / name, msh=converted)
        plans = plan_projects([shape], {name: cases}, template)
        for plan in plans:
            folder = base_dir / "CBAERO" / plan["folder"].name
            if not folder.resolve().is_relative_to(base_dir):
                raise ValueError(f"项目目录越界：{folder}")
            if folder.parent.exists() and not folder.parent.is_dir():
                raise FileExistsError(f"CBAERO 输出目录被文件占用：{folder.parent}")
            plan.update(folder=folder, input=folder / plan["input"].name, mesh=folder / plan["mesh"].name)
            if folder.exists():
                if not folder.is_dir() or not plan["input"].is_file() or not plan["mesh"].is_file():
                    raise FileExistsError(f"已有项目缺少完整同名输入文件，未覆盖：{folder}")
                check_content(plan["input"], plan["content"])
                if not filecmp.cmp(converted, plan["mesh"], shallow=False):
                    raise FileExistsError(f"已有项目 MSH 与基准不同，未覆盖：{plan['mesh']}")
                # 输入相同时允许复用，保留目录中的所有配置、日志和历史结果。
                plan["reused"] = True

        # 全部目标检查通过后再写正式输入；每个项目只生成 .cbaero/.msh。
        write_content(mesh, mesh_content)
        print(f"[网格] {'复用' if reused_mesh else '生成'} {mesh}", flush=True)
        for index, plan in enumerate(plans, 1):
            write_project(plan)
            print(f"[{index}/{len(plans)}] {'复用' if plan['reused'] else '生成'} {plan['folder']}；{plan['case_count']} 工况", flush=True)
        write_content(bat, bat_content)

    lines = [
        f"最终采用父级任务：{base_dir}；状态：PREPARED_INPUTS_NOT_RUN",
        f"入口：{Path(__file__).resolve()}；启动计算：{bat}",
        f"基准网格：{mesh}；由 {cas} 按 0.001 毫米转米核对；CBAERO scale=1",
        f"工况来源：{conditions} -> 基准五组工况；模板：{template} -> 主控设置",
        f"配置来源：{setup_template} -> 启动 BAT 的设置模板；本次仅校验拓扑及标签",
        "复用输入定义与生成函数，不复用变构模型的气动结果；原始 Sculptor 文件本次未参与修改",
        "高度为位势高度，US1976；动压 q=0.5*rho*(Ma*a)^2，kPa/100 转 bar",
        "参考量由基准主翼分区 6、7、9、10、11、13 的 XY 投影计算，单位 m2/m/m",
        "Sref={:.12g}，Cref={:.12g}，Bref={:.12g}".format(*references),
        "零舵偏基准网格；CG=(0,0,0) m 为统一力矩参考点，不是真实质量质心",
        "求解设置及容差沿用既有 CBAERO 主控与 STP/OPT 模板；本次未启动 CBSETUP 或 CBAERO",
        f"CBAERO/ 为独立基准批次，共 {len(plans)} 个项目、{len(cases)} 个工况；同内容复用，不同内容停止",
        "后续求解状态及日志索引位于本目录 results_analysis/analysis_summary.json",
    ]
    lines.extend(f"  {plan['folder'].relative_to(base_dir)}：{plan['case_count']} 工况；.cbaero/.msh 已准备"
                 for plan in plans)
    record_stage(base_dir, "基准构型输入", lines)
    if base_dir == DEFAULT_BASE.resolve():
        record_stage(base_dir.parent, "基准构型入口", [
            f"状态：PREPARED_INPUTS_NOT_RUN；独立基准批次 {len(plans)} 项目、{len(cases)} 工况",
            f"目录：{base_dir}；入口：{bat}",
            "统一 DOE 入口包含编号0基准和编号1～60变构模型；原有结果按完成记录验收后复用",
            f"本次仅准备输入，详细说明见 {base_dir.name}/任务说明.txt；求解由用户启动"])
    print(f"[完成] {len(plans)} 个项目、{len(cases)} 个工况已准备；启动文件：{bat}", flush=True)
    return len(plans), len(cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--conditions", type=Path, default=DEFAULT_CONDITIONS)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--setup-template", type=Path, default=DEFAULT_SETUP)
    args = parser.parse_args(argv)
    try:
        prepare(args.base_dir, args.conditions, args.template, args.setup_template)
    except Exception as exc:
        print(f"[错误] 基准 CBAERO 输入准备失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
