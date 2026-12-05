#!/usr/bin/env python3
"""在 Linux 串行运行 MA37B Fluent 工况，可选界面并汇总六分量。"""
import argparse
import csv
from contextlib import contextmanager
import filecmp
import gzip
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parent
MANIFEST = "cases_manifest.json"
TEMPLATE = "fluent_case.jou.in"
LOCAL_MESH = "input_mesh.cas"
CHECKPOINT_FILE = re.compile(r"(?P<stem>[^/\\]*?(?P<step>\d+))\.(?P<kind>cas|dat)(?:\.gz)?", re.I)
REPORT = "forces_moments.out"
RESULT = "case_result.json"
PROJECT = "MA37B_Base_New_Fluent_5Mach_5states"
SOLVER_PROFILE = "multimach_adaptive_cfl_single_smoothing"
MA12_LIMITS_COMMAND = "/solve/set/limits 0.01 5e10 1 20000 1e5"
MA12_LIMITS_JOURNAL = MA12_LIMITS_COMMAND + """

(if (not (and (= (rpgetvar 'pressure/min-limit) 0.01)
              (= (rpgetvar 'pressure/max-limit) 5e10)
              (= (rpgetvar 'temperature/min-limit) 1)
              (= (rpgetvar 'temperature/max-limit) 20000)
              (= (rpgetvar 'turb-viscosity/max-limit) 1e5)))
    (error "MA37B Ma12 solution limits were not applied"))
(begin (newline) (display "MA37B_LIMITS_READY 0.01 5e10 1 20000 1e5") (newline))
"""

COMPONENTS = ("CX", "CY", "CZ", "Cl", "Cm", "Cn")
REPORTS = ("fx-frd", "fy-frd", "fz-frd", "mx-frd", "my-frd", "mz-frd")
LOADS = ("FX_FRD_N", "FY_FRD_N", "FZ_FRD_N", "MX_FRD_Nm", "MY_FRD_Nm", "MZ_FRD_Nm")
STATES = {
    "REF": "Zero", "ALPHA_p5": "Zero", "BETA_p5": "Zero",
    "DE_p15": "De_p15", "DA_p10": "Da_p10", "DE_m15": "De_m15",
}
REQUIRED_STATES = ("REF", "ALPHA_p5", "BETA_p5", "DE_p15", "DA_p10")
DERIVATIVES = {
    "ALPHA_p5": ("alpha_deg", "alpha", ("CX", "CZ", "Cm")),
    "BETA_p5": ("beta_deg", "beta", ("CY", "Cl", "Cn")),
    "DE_p15": ("delta_e_deg", "delta_e", ("CX", "CZ", "Cm")),
    "DE_m15": ("delta_e_deg", "delta_e_negative", ("CX", "CZ", "Cm")),
    "DA_p10": ("delta_a_deg", "delta_a", ("CY", "Cl", "Cn")),
}
CASE_FIELDS = (
    "index", "case_id", "geometry_id", "state", "sample_use", "stage",
    "lhead_mm", "hbody_mm", "wbody_mm", "height_km", "mach", "alpha_ref_deg",
    "alpha_deg", "delta_alpha_deg", "beta_deg", "delta_e_deg", "delta_a_deg",
    "left_aileron_deg", "right_aileron_deg", "flow_type", "mass_kg", "load_factor", "temperature_k", "pressure_pa",
    "density_kg_m3", "velocity_m_s", "q_pa", "sref_m2", "cref_m", "bref_m",
)
SAVED = {"MONITOR_CONVERGED", "ITERATION_LIMIT_SAVED"}
H5_MAGIC = b"\x89HDF\r\n\x1a\n"
FATAL = re.compile(
    r"^\s*(?:error(?:\s+(?:at|object)\b[^:\r\n]*)?:|invalid command\b|"
    r"unknown command\b|fatal error\b)|"
    r"floating point exception|"
    # Solution Steering reports this recoverable event while lowering CFL.
    r"divergence detected(?![ \t]*-[ \t]*temporarily reducing courant number\b)|"
    r"amg solver divergence|"
    r"segmentation (?:fault|violation)|license checkout failed|unexpected license problem",
    re.I | re.M,
)
ITER_MARKER = re.compile(r"^MA37B_ITERATIONS_DONE (\d+) LIMIT\s*$", re.M)
SAVE_MARKER = re.compile(r"^MA37B_SAVE_DONE\s*$", re.M)
STEERING_MARKER = re.compile(r"^MA37B_STEERING_READY (?:subsonic|supersonic|hypersonic)\s*$", re.M)
FMG_LEVEL_ONE = re.compile(r"^\s*FMG: Finished work on level\s*=\s*1\s*$", re.M)
CFL_MARKER = re.compile(r"^MA37B_CFL (\d+) (\S+)\s*$", re.M)
RESIDUAL = re.compile(
    r"^\s*(\d+)[ \t]+((?:[+-]?\d+(?:\.\d*)?[eEdD][+-]?\d+[ \t]+){6})", re.M
)


def text_file(path):
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def mesh_path(case):
    path = Path(case["mesh"])
    expected_parent = Path(f"MA37B_DOE_Base_New_{case['geometry_id']}") / STATES[case["state"]]
    if path.is_absolute() or path.parent != expected_parent or path.suffix.lower() != ".cas":
        raise ValueError(f"算例与网格目录不匹配：{case['case_id']} → {path}")
    if not re.fullmatch(r"[A-Za-z0-9_]+\.cas", path.name):
        raise ValueError(f"网格文件名无效：{path.name}")
    if not (ROOT / path).resolve().is_relative_to(ROOT):
        raise ValueError(f"网格位于计算目录之外：{path}")
    return ROOT / path


def flight_tag(case):
    return f"H{case['height_km']:g}km_Ma{case['mach']:g}".replace('.', 'p')


def flow_type(case):
    expected = {0.6: "subsonic", 1.4: "supersonic", 4.: "hypersonic", 8.: "hypersonic", 12.: "hypersonic"}
    if case["mach"] not in expected or case.get("flow_type") != expected[case["mach"]]:
        raise ValueError(f"Ma/Flow Type不匹配：{case['case_id']}")
    return expected[case["mach"]]


def mach_tag(mach):
    return format(mach, "g").replace(".", "p")


def case_directory(case):
    path = mesh_path(case).parent / flight_tag(case) / case["state"]
    if path.is_symlink():
        raise ValueError(f"算例输出目录不能是符号链接：{path}")
    return path


def coeff_scales(case):
    force = case["q_pa"] * case["sref_m2"]
    return (force, force, force, force * case["bref_m"],
            force * case["cref_m"], force * case["bref_m"])


def monitor_rows(path):
    """按 .out 表头读取完整行，允许重复写入数值一致的分段边界行。"""
    content = text_file(path)
    lines = content.splitlines()
    if lines and not content.endswith("\n"):
        lines.pop()
    rows = []
    positions = None
    for line in lines:
        header = [name.lower() for name in re.findall(r'"([^"]+)"', line)]
        if all(name in header for name in REPORTS) and "iteration" in header:
            columns = len(header)
            positions = [header.index(name) for name in ("iteration", *REPORTS)]
            continue
        if positions is None or not re.match(r"^\s*\d+\s", line):
            continue
        cells = line.strip().split()
        if len(cells) != columns:
            raise ValueError("六分量 .out 数据列数不匹配")
        iteration = int(cells[positions[0]])
        values = tuple(float(cells[i].replace("D", "E").replace("d", "e")) for i in positions[1:])
        if not all(map(math.isfinite, values)):
            raise ValueError(f"六分量 .out 在第 {iteration} 步出现 NaN 或 Inf")
        if rows and iteration == rows[-1][0]:
            if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)
                       for a, b in zip(values, rows[-1][1])):
                raise ValueError(f"第 {iteration} 步重复且六分量不一致")
            continue
        if rows and iteration < rows[-1][0]:
            raise ValueError("监控的迭代号倒退")
        rows.append((iteration, values))
    return rows


def window_ranges(rows, iteration, window, scales):
    recent = rows[-window:]
    if [n for n, _ in recent] != list(range(iteration - window + 1, iteration + 1)):
        return None
    return tuple((max(col) - min(col)) / scale
                 for col, scale in zip(zip(*(v for _, v in recent)), scales))


def convergence_status(rows, iteration, settings, scales, mode):
    """显示与停止判断同口径的窗口峰峰值；不改变收敛阈值。"""
    window, tolerance = settings["window"], settings["tol"]
    ranges = window_ranges(rows, iteration, window, scales)
    if ranges is None:
        return f"窗口不足/不连续（需 {window} 步） | tol={tolerance:.3e}"
    values = list(zip(COMPONENTS, ranges))
    if mode == "top3":
        values = sorted(values, key=lambda item: item[1], reverse=True)[:3]
    details = " ".join(f"{name}={value:.3e}" for name, value in values)
    passed = sum(value <= tolerance for value in ranges)
    status = "窗口达标" if passed == len(COMPONENTS) else "窗口超限"
    eligibility = ("未到" if iteration < settings["min_iterations"] else "已到")
    return (f"窗口峰峰值[{mode}] {details} | tol={tolerance:.3e}"
            f" | 最大/tol={max(ranges)/tolerance:.3g} | {status} {passed}/6"
            f" | {eligibility}最小迭代 {settings['min_iterations']}")


def make_journal(case, settings, template, gui="on", plot_coefficients="off", plot_every=20):
    def number(x):
        return format(x, ".16g")

    tokens = {name.upper(): number(value) for name, value in case.items()
              if isinstance(value, (int, float))}
    tokens.update(TUI=settings["tui_version"], CASE_ID=case["case_id"], FLOW_TYPE=flow_type(case),
                  HIGH_SPEED_NUMERICS=("/solve/set/high-speed-numerics/enable? yes"
                                      if flow_type(case) == "hypersonic" else ""),
                  SOLUTION_LIMITS=MA12_LIMITS_JOURNAL if case["mach"] == 12. else "",
                  FMG_ENABLED="#f" if settings.get("fmg") == "off" else "#t",
                  MESH=LOCAL_MESH,
                  ITERATIONS=str(settings["iterations"]), CHECK_EVERY=str(settings["check_every"]),
                  RESIDUAL_PLOT="yes" if gui == "on" else "no")
    for name, value in zip(("NI", "NJ", "NK"), case["flow_direction_basic"]):
        tokens[name] = number(value)
    axes = ("-1 0 0", "0 1 0", "0 0 -1")
    center = " ".join(map(number, case["moment_origin_basic_m"]))
    walls = ('("elev" "fuslage" "l_aileron" "l_m_wing" "l_tail" "l_wing" '
             '"r_aileron" "r_m_wing" "r_tail" "r_wing")')
    reports = []
    for i, name in enumerate(REPORTS):
        options = (f"force force-vector {axes[i]}" if i < 3 else
                   f"moment mom-axis {axes[i-3]} mom-center {center} scaled? no")
        reports.append(f"/solve/report-definitions/add {name} {options} thread-names {walls} per-zone? no q")
    tokens["REPORTS"] = "\n".join(reports)
    plots = []
    if gui == "on" and plot_coefficients == "on":
        for i, (component, report, scale) in enumerate(zip(COMPONENTS, REPORTS, coeff_scales(case))):
            name = component.lower() + "-monitor"
            unit = "N" if i < 3 else "N m"
            expression = f"{{{report}}} / ({number(scale)} [{unit}])"
            plots.append(f'/solve/report-definitions/add {name} single-val-expression define "{expression}" q')
            plots.append(f'/solve/report-plots/add {component.lower()}-convergence '
                         f'report-defs ({name}) frequency {plot_every} active? yes '
                         f'title "{component} convergence" q')
    tokens["COEFFICIENT_PLOTS"] = "\n".join(plots)
    return re.sub(r"@([A-Z_0-9]+)@", lambda m: tokens[m[1]], template)


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def stop_solver(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_solver(work, binary, nproc, settings, scales, idle_timeout, label, batch_start, gui="on",
               monitor_coefficients="top3", monitor_every=50):
    started = time.monotonic()
    latest_notice = started
    last_activity = started
    previous_sizes = None
    transcript = work / "fluent.trn"
    log = work / "fluent.log"
    monitor = work / REPORT
    stop_request = work / "exit-fluent"
    request_iteration = None
    next_monitor, last_monitor = monitor_every, 0
    check_every = settings["check_every"]
    next_check = ((settings["min_iterations"] + check_every - 1) // check_every) * check_every
    command = [binary, "3ddp"]
    if gui == "off":
        command.append("-g")
    command.extend([f"-t{nproc}", "-i", "run.jou"])
    print(f"[启动命令] {shlex.join(command)} | 工作目录 {work}", flush=True)
    with log.open("wb") as output:
        proc = subprocess.Popen(command,
                                cwd=work, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                exited = proc.poll() is not None
                native = text_file(transcript)
                console = text_file(log)
                if not exited:
                    # A warning can arrive in several writes. Classify complete lines.
                    native = native[:native.rfind("\n") + 1]
                    console = console[:console.rfind("\n") + 1]
                source = transcript
                problem = FATAL.search(native)
                if problem is None:
                    source = log
                    problem = FATAL.search(console)
                if problem:
                    lines = problem.string[problem.start():].lstrip().splitlines()
                    detail = lines[0].strip()
                    if len(lines) > 1 and lines[1].lstrip().lower().startswith("error object:"):
                        detail += " | " + lines[1].strip()
                    raise ValueError(f"{detail[:350]}；日志 {source}")
                rows = monitor_rows(monitor)
                iteration = rows[-1][0] if rows else 0
                monitor_time = time.monotonic()
                if monitor_coefficients != "off":
                    for index, (step, _) in enumerate(rows):
                        if step >= next_monitor:
                            detail = convergence_status(rows[:index+1], step, settings, scales, monitor_coefficients)
                            print(f"{label} {step}/{settings['iterations']} 步"
                                  f" | 当前 {duration(monitor_time-started)} | 累计 {duration(monitor_time-batch_start)}"
                                  f" | {detail}", flush=True)
                            last_monitor = step
                            next_monitor = (step // monitor_every + 1) * monitor_every
                    if exited and iteration > last_monitor:
                        detail = convergence_status(rows, iteration, settings, scales, monitor_coefficients)
                        print(f"{label} {iteration}/{settings['iterations']} 步"
                              f" | 当前 {duration(monitor_time-started)} | 累计 {duration(monitor_time-batch_start)}"
                              f" | {detail}", flush=True)
                if exited:
                    return proc.returncode, native + "\n" + console, request_iteration
                if (request_iteration is None and
                        next_check <= iteration < settings["iterations"]):
                    next_check = (iteration // check_every + 1) * check_every
                    ranges = window_ranges(rows, iteration, settings["window"], scales)
                    if ranges is not None and max(ranges) <= settings["tol"]:
                        stop_request.touch()
                        request_iteration = iteration
                        print(f"{label} 第 {iteration} 步六分量窗口通过（最大峰峰值 {max(ranges):.3g}），"
                              "已发出 Fluent 原生保存并退出请求。", flush=True)
                now = time.monotonic()
                sizes = tuple(p.stat().st_size if p.exists() else 0 for p in (transcript, log, monitor))
                if sizes != previous_sizes:
                    last_activity = now
                    previous_sizes = sizes
                elif now - last_activity >= idle_timeout:
                    raise ValueError(f"原生日志和监控连续 {idle_timeout} 秒无更新")
                if now - latest_notice >= 20:
                    detail = (" | " + convergence_status(rows, iteration, settings, scales, monitor_coefficients)
                              if monitor_coefficients != "off" else "")
                    print(f"{label} {iteration}/{settings['iterations']} 步"
                          f" | 当前 {duration(now-started)} | 累计 {duration(now-batch_start)}{detail}",
                          flush=True)
                    latest_notice = now
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            stop_solver(proc)
            raise
        finally:
            stop_request.unlink(missing_ok=True)


def native_pair(work, allow_hdf5=False):
    """新结果验收 Legacy 文件，回读历史结果时兼容旧 HDF5 文件。"""
    has_legacy = any((work / f"solution.{kind}").exists() for kind in ("cas", "dat"))
    extension = ".h5" if allow_hdf5 and not has_legacy else ""
    for kind in ("cas", "dat"):
        path = work / f"solution.{kind}{extension}"
        if path.stat().st_size <= 512:
            raise ValueError(f"保存文件过小：{path.name}")
        with path.open("rb") as f:
            header = f.read(256)
        if extension:
            if not header.startswith(H5_MAGIC):
                raise ValueError(f"保存文件缺少 HDF5 标识：{path.name}")
        elif not re.match(rb'\s*\(\s*0\s+"', header):
            raise ValueError(f"保存文件头不符合 Fluent Legacy 格式：{path.name}")
    return "HDF5" if extension else "LEGACY"


def checkpoint_written(transcript, names):
    return bool(names) and all(
        re.search(r'^[ \t]*(?:Writing|Wrote)[ \t]+[^\r\n]*?(?<![\w.-])'
                  + re.escape(name) + r'(?![\w.-])', transcript, re.I | re.M)
        for name in names
    )


def checkpoint_referenced(work, names):
    """解析 Fluent 写出的重启说明，只读取记录的本地文件名。"""
    expected = {}
    for name in names:
        match = CHECKPOINT_FILE.fullmatch(name)
        if match is None:
            return False
        expected[match["kind"].lower()] = {name, match["stem"], f"{match['stem']}.{match['kind']}"}
    references = {}
    for line in text_file(work / "#restart.inp").splitlines()[:12]:
        command = line.split(maxsplit=1)
        if len(command) != 2:
            continue
        kind = {"rc": "cas", "rd": "dat", "/file/read-case": "cas", "/file/read-data": "dat"}.get(command[0])
        if kind is not None:
            args = shlex.split(command[1])
            if len(args) == 1:
                path = Path(args[0])
                if path.parent in (Path("."), work):
                    references[kind] = path.name
    return expected.keys() == references.keys() == {"cas", "dat"} and all(
        references[kind] in variants for kind, variants in expected.items()
    )


def normalize_checkpoint(work, iteration, transcript):
    """检查保存步的一对原生检查点，解压后统一为 Legacy 文件名。"""
    files = {}
    stems = set()
    for path in work.iterdir():
        match = CHECKPOINT_FILE.fullmatch(path.name)
        if not match or int(match["step"]) != iteration or not path.is_file():
            continue
        kind = match["kind"].lower()
        if kind in files:
            raise ValueError(f"第 {iteration} 步的原生检查点重名：{files[kind].name}、{path.name}")
        stems.add(match["stem"])
        files[kind] = path
    names = [path.name for path in files.values()]
    if files.keys() != {"cas", "dat"} or len(stems) != 1:
        present = sorted(path.name for path in work.iterdir()
                         if path.is_file() and re.search(r"\.(?:cas|dat)(?:\.(?:gz|h5))?$", path.name, re.I)
                         and path.name != LOCAL_MESH)
        raise ValueError(f"缺少第 {iteration} 步配套检查点，目录中候选：{', '.join(present) or '无'}")
    if not checkpoint_written(transcript, names) and not checkpoint_referenced(work, names):
        raise ValueError(f"检查点文件已存在，但日志和重启说明均缺少配套写出证据：{', '.join(names)}")
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=work) as directory:
        pending = Path(directory)
        for kind, path in files.items():
            destination = pending / f"solution.{kind}"
            reader = gzip.open if path.suffix.lower() == ".gz" else open
            try:
                with reader(path, "rb") as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            except (EOFError, zlib.error) as exc:
                raise ValueError(f"原生检查点不完整：{path.name}") from exc
        native_pair(pending)
        destinations = [work / f"solution.{kind}" for kind in files]
        for path in destinations:
            if path.exists() and not filecmp.cmp(pending / path.name, path, shallow=False):
                raise ValueError(f"目标 {path.name} 已存在且与检查点内容不同")
        for path in destinations:
            if not path.exists():
                (pending / path.name).replace(path)
    return names


def check_cfl_history(transcript, iteration, check_every, checkpoint=False, fmg=True):
    initialized = (bool(FMG_LEVEL_ONE.search(transcript)) if fmg else
                   bool(re.search(r"^MA37B_FMG_ENABLED #f\s*$", transcript, re.M))
                   and not FMG_LEVEL_ONE.search(transcript))
    if not STEERING_MARKER.search(transcript) or not initialized:
        raise ValueError("日志缺少Solution Steering或对应FMG开关的初始化证据")
    history = {int(step): float(value) for step, value in CFL_MARKER.findall(transcript)}
    expected = set(range(check_every, iteration, check_every))
    if not checkpoint:
        expected.add(iteration)
    if (not expected <= history.keys() <= expected | {iteration} or
            not all(0 < cfl <= 200 for cfl in history.values())):
        raise ValueError("实际 CFL 的定期记录缺失或超出 (0, 200]")
    return min(history.values(), default=None), max(history.values(), default=None)


def collect(case):
    """已有结果须通过同工况核对、文件回读和末步与监控的一致性检查。"""
    work = case_directory(case)
    if not work.exists():
        if not mesh_path(case).is_file():
            return {"status": "INPUT_MISSING", "message": f"缺少网格 {case['mesh']}"}
        return {"status": "NOT_RUN"}
    try:
        out = read_json(work / RESULT)
        if out["status"] not in SAVED:
            return out
        if out["case"] != case or out["exit_code"] != 0:
            raise ValueError("已有结果的工况或退出状态不匹配")
        transcript = text_file(work / "fluent.trn") + "\n" + text_file(work / "fluent.log")
        checkpoint_names = out.get("checkpoint_files")
        if checkpoint_names:
            saved = (checkpoint_written(transcript, checkpoint_names)
                     or checkpoint_referenced(work, checkpoint_names))
        else:
            saved = SAVE_MARKER.search(transcript)
        if not saved:
            raise ValueError("未找到实际保存完成标记")
        native_format = native_pair(work, allow_hdf5=True)
        rows = monitor_rows(work / REPORT)
        if not rows or rows[-1][0] != out["iteration"]:
            raise ValueError("已有六分量监控与保存步不一致")
        if "window" in out.get("settings", {}) and out.get("max_coefficient_range") not in (None, ""):
            ranges = window_ranges(rows, out["iteration"], out["settings"]["window"], coeff_scales(case))
            if ranges is None or not math.isclose(max(ranges), out["max_coefficient_range"],
                                                  rel_tol=1e-6, abs_tol=1e-12):
                raise ValueError("forces_moments.out 窗口峰峰值与 case_result.json 不一致（窗口不足/不连续或数值不符）；"
                                 "疑似手动重算后未同步更新 case_result.json，拒绝将新六分量与旧状态/残差/CFL混拼")
        return {**out, "native_format": native_format, **dict(zip(LOADS, rows[-1][1])),
                **{key: v / scale for key, v, scale in zip(COMPONENTS, rows[-1][1], coeff_scales(case))}}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "UNVERIFIED_EXISTING", "message": str(exc)}


def finalize_saved_run(work, status, transcript, *, recover=False):
    settings = status["settings"]
    expected = flow_type(status["case"])
    if not re.search(r"^MA37B_STEERING_READY " + re.escape(expected) + r"\s*$", transcript, re.M):
        raise ValueError(f"原生Solution Steering Flow Type未确认：{expected}")
    request_iteration = status.get("monitor_request_iteration")
    markers = {int(i) for i in ITER_MARKER.findall(transcript)}
    rows = monitor_rows(work / REPORT)
    if len(markers) == 1 and SAVE_MARKER.search(transcript):
        iteration = markers.pop()
        mode = "LIMIT"
        if iteration != settings["iterations"]:
            raise ValueError(f"迭代上限与保存步不匹配：{iteration}")
    elif (request_iteration is not None or recover) and rows:
        iteration = rows[-1][0]
        mode = "MONITOR"
        if (not settings["min_iterations"] <= iteration <= settings["iterations"] or
                (request_iteration is not None and not 0 < request_iteration <= iteration)):
            raise ValueError(f"检查点保存步 {iteration} 与停止请求不一致")
    else:
        raise ValueError("缺少有效迭代和保存完成标记")
    if mode == "LIMIT":
        status["native_format"] = native_pair(work)
        status["iteration"] = iteration
        status["status"] = "SAVED_STEERING_INVALID"
    status["min_courant"], status["max_courant"] = check_cfl_history(
        transcript, iteration, settings["check_every"], checkpoint=mode == "MONITOR",
        fmg=settings.get("fmg") != "off")
    if mode == "LIMIT":
        status["status"] = "SAVED_MONITOR_INVALID"
    if not rows or rows[-1][0] != iteration:
        raise ValueError(f"没有与保存步 {iteration} 对应的完整六分量行")
    scales = coeff_scales(status["case"])
    ranges = window_ranges(rows, iteration, settings["window"], scales)
    stable = iteration >= settings["min_iterations"] and ranges is not None and max(ranges) <= settings["tol"]
    if mode == "MONITOR" and not stable:
        raise ValueError("保存时的监控窗口复核未通过")
    residuals = [float(v.replace("D", "E").replace("d", "e"))
                 for n, block in RESIDUAL.findall(transcript) if int(n) == iteration
                 for v in block.split()]
    if not all(map(math.isfinite, residuals)):
        raise ValueError("保存步的原生残差不有限")
    if mode == "MONITOR":
        status["checkpoint_files"] = normalize_checkpoint(work, iteration, transcript)
        status["native_format"] = "LEGACY"
        status["iteration"] = iteration
    status.update(status="MONITOR_CONVERGED" if stable else "ITERATION_LIMIT_SAVED",
                  stop_reason=mode.lower(),
                  max_scaled_residual=max(residuals, default=None),
                  max_coefficient_range=max(ranges, default=None) if ranges else None)


def recover_checkpoint(case):
    """用已结束算例的记录验收其原生检查点。"""
    work = case_directory(case)
    label = f"[恢复] {case['case_id']}"
    try:
        status = read_json(work / RESULT)
        if status.get("case") != case or status.get("exit_code") != 0:
            raise ValueError("已有运行记录的工况或 Fluent 退出状态不匹配")
        if status["status"] in SAVED:
            verified = collect(case)
            if verified["status"] not in SAVED:
                raise ValueError(verified["message"])
            print(f"{label} 已验收，第 {verified['iteration']} 步", flush=True)
            return True
        if status["status"] != "FAILED":
            raise ValueError(f"当前状态为 {status['status']}，请核对保留的文件")
        transcript = text_file(work / "fluent.trn") + "\n" + text_file(work / "fluent.log")
        if FATAL.search(transcript):
            raise ValueError("原生求解日志包含错误")
        finalize_saved_run(work, status, transcript, recover=True)
        status.pop("message", None)
        status["recovered_checkpoint"] = True
        write_json(work / RESULT, status)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"{label} 未恢复；{exc}", file=sys.stderr, flush=True)
        return False
    print(f"{label} {status['status']} | 第 {status['iteration']} 步", flush=True)
    return True


@contextmanager
def case_claim(case, enabled):
    """集群节点共用manifest读锁，各工况独立互斥；锁文件不删除以保持inode。"""
    if not enabled:
        yield True
        return
    import fcntl
    folder = ROOT / "results_analysis" / "fluent_case_locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (case["case_id"] + ".lock")).open("a") as claim:
        try:
            fcntl.flock(claim.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[占用] {case['case_id']} 正由其它终端/节点处理，本次不重复运行。", flush=True)
            yield False
            return
        yield True


def run_case(case, settings, template, binary, args, label, batch_start):
    if case["mach"] == 12.:
        settings = dict(settings, solution_limits_command=MA12_LIMITS_COMMAND)
    work = case_directory(case)
    if work.exists():
        old = collect(case)
        if old["status"] in SAVED and old.get("settings") == settings and not args.rerun:
            print(f"{label} 复用已保存结果（第 {old['iteration']} 步）", flush=True)
            return True
        if old["status"] in SAVED and not args.rerun:
            print(f"{label} 求解设置不同，保留 {work.relative_to(ROOT)} 的结果。"
                  "请在独立工程目录运行新版。", flush=True)
            return False
        can_retry = (args.retry_failed and old["status"] in {"FAILED", "INTERRUPTED"}
                     and old.get("case") == case
                     and not any(CHECKPOINT_FILE.fullmatch(path.name) for path in work.iterdir())
                     and not any((work / name).exists() for name in
                                 ("solution.cas", "solution.dat", "solution.cas.h5", "solution.dat.h5")))
        can_rerun = args.rerun and read_json(work / RESULT).get("case") == case
        if not (can_retry or can_rerun):
            print(f"{label} 跳过已有目录 {work.relative_to(ROOT)}"
                  f"（状态 {old['status']}，--retry-failed 重试无流场失败项，"
                  "--rerun 归档并重算指定工况）", flush=True)
            return False
        archive = work.parent / "results_analysis" / "solver_attempts"
        if not archive.resolve().is_relative_to(ROOT):
            raise ValueError("求解记录归档目录位于工程之外")
        archive.mkdir(parents=True, exist_ok=True)
        kind = "rerun" if can_rerun else "failed"
        attempt = 1
        while (archive / f"{work.name}_{kind}_{attempt}").exists():
            attempt += 1
        destination = archive / f"{work.name}_{kind}_{attempt}"
        work.rename(destination)
        print(f"{label} 重新计算，旧记录保存在 {destination.relative_to(ROOT)}", flush=True)

    started = time.monotonic()
    status = {"case": case, "settings": settings, "gui": args.gui, "status": "FAILED",
              "plot_coefficients": args.plot_coefficients if args.gui == "on" else "off",
              "plot_every": args.plot_every, "monitor_coefficients": args.monitor_coefficients,
              "monitor_every": args.monitor_every}
    interrupted = False
    created = False
    try:
        source_mesh = mesh_path(case)
        if not source_mesh.is_file():
            raise OSError(f"缺少网格 {case['mesh']}")
        work.parent.mkdir(parents=True, exist_ok=True)
        work.mkdir()
        created = True
        # The native checkpoint uses the input case basename and directory.
        shutil.copyfile(source_mesh, work / LOCAL_MESH)
        (work / "run.jou").write_text(
            make_journal(case, settings, template, args.gui, args.plot_coefficients, args.plot_every),
            encoding="utf-8")
        scales = coeff_scales(case)
        code, transcript, request_iteration = run_solver(
            work, binary, args.nproc, settings, scales, args.idle_timeout, label, batch_start, args.gui,
            monitor_coefficients=args.monitor_coefficients, monitor_every=args.monitor_every)
        status["exit_code"] = code
        status["monitor_request_iteration"] = request_iteration
        if code != 0:
            tail = "\n".join(transcript.splitlines()[-20:]).strip()
            raise ValueError(f"Fluent 退出码 {code}；日志 {work / 'fluent.log'}\n{tail}")
        finalize_saved_run(work, status, transcript)
        if status["stop_reason"] == "limit" and request_iteration is not None:
            print(f"{label} Fluent 已运行至上限，按上限保存验收。", flush=True)
    except (OSError, ValueError) as exc:
        status["message"] = str(exc)
    except KeyboardInterrupt:
        status.update(status="INTERRUPTED", message="用户停止整批运行")
        interrupted = True
    finally:
        if created:
            (work / LOCAL_MESH).unlink(missing_ok=True)

    status["elapsed_seconds"] = round(time.monotonic() - started, 2)
    if created:
        write_json(work / RESULT, status)
        if status["status"] in SAVED and checkpoint_written(transcript, status.get("checkpoint_files") or []):
            for name in [*status["checkpoint_files"], "#restart.inp"]:
                try:
                    (work / name).unlink(missing_ok=True)
                except OSError as exc:
                    print(f"{label} 已验收，保留原生文件 {name}；{exc}", flush=True)
    print(f"{label} {status['status']}"
          f"{' | 第 ' + str(status['iteration']) + ' 步' if 'iteration' in status else ''}"
          f" | 用时 {duration(status['elapsed_seconds'])}"
          f"{' | ' + status['message'] if 'message' in status else ''}", flush=True)
    if interrupted:
        raise KeyboardInterrupt
    return status["status"] in SAVED


def write_csv(path, columns, rows):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def export_results(cases, selected_ids, elapsed):
    machs = sorted({c["mach"] for c in cases})
    scope = "Ma" + "_".join(mach_tag(m) for m in machs)
    analysis = ROOT / "results_analysis"
    analysis.mkdir(exist_ok=True)
    rows = []
    groups = defaultdict(dict)
    fields = ("status", "solver_profile", "native_format", "stop_reason", "monitor_request_iteration",
              "iteration", "elapsed_seconds",
              "min_courant", "max_courant", "max_scaled_residual", "max_coefficient_range", "message")
    for case in cases:
        out = collect(case)
        work = case_directory(case).relative_to(ROOT).as_posix()
        row = {**case, **out, "run_directory": work}
        row["solver_profile"] = out.get("settings", {}).get(
            "solver_profile", "previous" if out["status"] in SAVED else "")
        row.update({f"moment_ref_{axis}_BASIC_m": value
                    for axis, value in zip("XYZ", case["moment_origin_basic_m"])})
        rows.append(row)
        groups[case["geometry_id"],case["mach"],case["height_km"]][case["state"]] = row
    write_csv(analysis / f"{PROJECT}_{scope}_coefficients.csv",
              (*CASE_FIELDS, "mesh", "run_directory", "moment_ref_X_BASIC_m",
               "moment_ref_Y_BASIC_m", "moment_ref_Z_BASIC_m", *fields, *LOADS, *COMPONENTS), rows)

    models = []
    derivative_names = tuple(f"{c}_{kind}_per_rad" for _, kind, comps in DERIVATIVES.values()
                             for c in comps)
    for group in groups.values():
        reference = group.get("REF")
        if reference is None:
            continue
        result = dict(reference)
        result.update({s + "_status": group.get(s, {}).get("status", "NOT_RUN") for s in STATES})
        result["complete_five_states"] = (
            all(result[s + "_status"] in SAVED for s in REQUIRED_STATES)
            and len({group[s]["solver_profile"] for s in REQUIRED_STATES if s in group}) == 1
        )
        if reference["status"] in SAVED:
            for component in ("CX", "CZ", "Cm"):
                result[component + "0"] = reference[component]
            for state, (angle, kind, comps) in DERIVATIVES.items():
                moved = group.get(state, {})
                if (moved.get("status") not in SAVED or
                        moved["solver_profile"] != reference["solver_profile"]):
                    continue
                span = math.radians(moved[angle] - reference[angle])
                for component in comps:
                    result[f"{component}_{kind}_per_rad"] = (moved[component] - reference[component]) / span
        models.append(result)
    write_csv(analysis / f"{PROJECT}_{scope}_model_coefficients.csv",
              ("geometry_id", "sample_use", "lhead_mm", "hbody_mm", "wbody_mm", "mach", "height_km",
               "alpha_ref_deg", "flow_type", "mass_kg", "load_factor", "solver_profile", "complete_five_states", *(s + "_status" for s in STATES),
               "CX0", "CZ0", "Cm0", *derivative_names), models)
    counts = dict(Counter(r["status"] for r in rows))
    status_path = analysis / f"fluent_{scope}_summary.json"
    summary = read_json(status_path) if status_path.exists() else {}
    state = ("ALL_CASES_SAVED" if all(r["status"] in SAVED for r in rows) else
             "PARTIAL_OR_PENDING")
    summary["fluent_solver"] = state
    summary["fluent_batch"] = {
        "status": state, "cases": len(cases), "counts": counts, "selected_machs": machs,
        "selected_cases": len(selected_ids), "elapsed_seconds": round(elapsed, 2),
        "complete_five_state_sets": sum(r["complete_five_states"] for r in models),
        "cases_with_issue": [{"case_id": r["case_id"], "status": r["status"],
                              "message": r.get("message", ""), "run_directory": r["run_directory"]}
                             for r in rows if r["status"] not in SAVED | {"NOT_RUN"}],
        "engineering_validation": "NOT_PERFORMED",
    }
    write_json(status_path, summary)
    (analysis / "文件说明.txt").write_text(
        "Fluent系数：带Ma标签的coefficients.csv为所选Ma原生六分量、FRD系数、力矩参考点BASIC m、质量kg与状态。\n"
        "model_coefficients.csv按构型/Ma/高度分组，含基准系数及每rad五状态单边差分；缺项留空。\n"
        "fluent_Ma..._summary.json只评价本次选择的Ma，记录已保存、监控收敛、上限保存、失败和未运行。\n"
        "Pointwise的analysis_summary.json与*.pointwise.log属于网格检查；fluent_preparation.json属于输入准备。\n"
        "cluster_Ma..._节点列表_summary.json记录集群分配/节点及提取退出码；同名.lock防重复提交。\n"
        "fluent_case_locks/*.lock为跨节点工况互斥锁，进程退出释放；运行时不要删除锁文件。\n"
        "cluster_logs/任务范围/节点.log按节点追加完整SSH/worker输出；总终端默认只显示工况结果摘要。\n",
        encoding="utf-8")
    note_path = ROOT / "任务说明.txt"
    note = text_file(note_path)
    note = re.sub(r"(?m)^Fluent 批处理回读状态 " + re.escape(scope) + r" .*\n?", "", note).rstrip()
    note_path.write_text(f"{note}\n\nFluent 批处理回读状态 {scope} {state}。{counts}。"
                         f"逐工况和模型系数见 results_analysis。\n", encoding="utf-8")
    print(f"[汇总] {counts} | 总用时 {duration(elapsed)} | {analysis}", flush=True)


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    mach_options = parser.add_mutually_exclusive_group()
    mach_options.add_argument("--mach", type=float, nargs="+", help="仅计算/提取指定Ma，例如 --mach 0.6 4")
    mach_options.add_argument("--all-mach", action="store_true", help="全部5个Ma（默认）")
    parser.add_argument("-n", "--nproc", type=int, default=8, help="Fluent 并行核数")
    parser.add_argument("--gui", choices=("on", "off"), default="on",
                        help="on 显示 Fluent 界面（默认），off 无界面运行")
    parser.add_argument("--plot-coefficients", choices=("on", "off"), default="off",
                        help="六分量系数绘图开关，默认 off；仅在 --gui on 时生效")
    parser.add_argument("--plot-every", type=int, default=20,
                        help="六分量图的刷新间隔（迭代步），默认 20；不影响每步文件输出")
    parser.add_argument("--monitor-coefficients", choices=("top3", "all", "off"), default="top3",
                        help="终端窗口峰峰值显示：top3最大三项（默认）、all全部六项、off关闭")
    parser.add_argument("--monitor-every", type=int, default=50,
                        help="终端窗口峰峰值输出间隔（迭代步），默认50；1为逐步输出，不改变停止检查间隔")
    parser.add_argument("--case", action="append", help="指定工况 ID，可重复传入")
    parser.add_argument("--start", type=int, help="起始工况序号（工况表序号，包含此项）")
    parser.add_argument("--end", type=int, help="结束工况序号（工况表序号，包含此项）")
    parser.add_argument("--retry-failed", action="store_true",
                        help="归档并重试没有已保存流场的 FAILED/INTERRUPTED 工况")
    parser.add_argument("--fmg", choices=("on", "off"), default="on", help="FMG初始化开关；off保留Hybrid初始化")
    parser.add_argument("--iterations", type=int, default=2000, help="单工况迭代上限")
    parser.add_argument("--min-iterations", type=int, default=1000, help="允许提前停止的最小迭代号")
    parser.add_argument("--window", type=int, default=200, help="连续监控窗口长度")
    parser.add_argument("--tol", type=float, default=2e-5, help="各六分量系数的绝对峰峰值上限")
    parser.add_argument("--check-every", type=int, default=50, help="外部收敛判断间隔（步），Fluent 连续迭代")
    parser.add_argument("--idle-timeout", type=int, default=900, help="原生输出无更新的超时秒数")
    parser.add_argument("--tui-version", default="24.1", help="Fluent TUI 兼容版本")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="检查工况、网格和生成 JOU，随后退出")
    options.add_argument("--extract-only", action="store_true", help="只从已有结果汇总六分量和导数")
    options.add_argument("--recover-checkpoint", action="store_true",
                         help="核对并整理已写出的检查点，然后汇总六分量")
    options.add_argument("--rerun", action="store_true",
                         help="归档 --case 明确指定的已有结果，然后从网格重新计算并汇总")
    parser.add_argument("--cluster-worker", action="store_true",
                        help="集群内部入口：需明确--case，共享全局锁、逐工况互斥，结束不写公共汇总")
    return parser


def validate_options(args, parser):
    if args.rerun and not args.case:
        parser.error("--rerun 需要通过 --case 明确指定重算工况")
    if args.rerun and args.retry_failed:
        parser.error("--rerun 与 --retry-failed 请选择一项")
    if min(args.plot_every, args.monitor_every) <= 0:
        parser.error("--plot-every 和 --monitor-every 必须为正整数")
    if (not 2 <= args.window <= args.min_iterations <= args.iterations or
            min(args.nproc, args.check_every, args.idle_timeout) <= 0 or
            not math.isfinite(args.tol) or args.tol <= 0):
        parser.error("需满足 2 ≤ window ≤ min-iterations ≤ iterations，核数、步长、超时和阈值为正")
    if not re.fullmatch(r"\d{2}\.\d", args.tui_version):
        parser.error("TUI 版本应类似 24.1")

    if args.cluster_worker and (not args.case or args.check or args.extract_only or args.recover_checkpoint):
        parser.error("--cluster-worker需指定--case且仅用于计算；检查、提取、恢复使用普通入口")

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_options(args, parser)

    with (ROOT / MANIFEST).open(encoding="utf-8") as manifest:
        source = json.load(manifest)
        if source.get("mesh_unit") != "mm" or source.get("coefficient_frame") != "FRD":
            raise ValueError("清单必须使用毫米网格及 FRD 系数约定")
        cases = source["cases"]
        ids = {c["case_id"] for c in cases}
        if not cases or len(ids) != len(cases):
            raise ValueError("工况清单为空或含重复工况 ID")
        if [c["index"] for c in cases] != list(range(1, len(cases) + 1)):
            raise ValueError("清单序号必须按工况表从 1 连续排列")
        for case in cases:
            if not isinstance(case["geometry_id"], int) or case["geometry_id"] < 0:
                raise ValueError(f"无效构型序号：{case['geometry_id']}")
            if case["case_id"] != f"MA37B_Fluent_{case['geometry_id']}_Ma{mach_tag(case['mach'])}_{case['state']}":
                raise ValueError(f"工况编号、构型、状态不一致：{case['case_id']}")
            mesh_path(case)
            flow_type(case)
        all_count = len(cases)
        available = {c["mach"] for c in cases}
        wanted = set(args.mach) if args.mach else available
        if wanted - available:
            raise ValueError(f"未知Ma：{sorted(wanted-available)}；可选{sorted(available)}")
        cases = [c for c in cases if c["mach"] in wanted]
        ids = {c["case_id"] for c in cases}
        selected_ids = set(args.case or ids)
        if selected_ids - ids:
            raise ValueError("找不到工况 " + ", ".join(sorted(selected_ids - ids)))
        first = 1 if args.start is None else args.start
        last = all_count if args.end is None else args.end
        if not 1 <= first <= last <= all_count:
            parser.error(f"工况范围应满足 1 ≤ start ≤ end ≤ {all_count}")
        selected = [c for c in cases if c["case_id"] in selected_ids and first <= c["index"] <= last]
        if not selected:
            parser.error("指定的 --case 与序号范围内没有共同工况")
        selected_ids = {c["case_id"] for c in selected}
        settings = {k: getattr(args, k) for k in
                    ("iterations", "min_iterations", "window", "tol", "check_every", "tui_version")}
        settings["solver_profile"] = SOLVER_PROFILE
        if args.fmg == "off":
            settings.update(fmg="off", solver_profile=SOLVER_PROFILE + "_no_fmg")
        template = (ROOT / TEMPLATE).read_text(encoding="utf-8")
        if args.check:
            missing = set()
            for case in selected:
                if not mesh_path(case).is_file():
                    missing.add(case["mesh"])
                make_journal(case, settings, template, args.gui, args.plot_coefficients, args.plot_every)
                print(f"[检查 {case['index']}/{all_count}] {case['case_id']} → {case['mesh']}")
            print(f"[检查] {len(selected)} 工况，{len({c['mesh'] for c in selected})} 份独立网格。"
                  f"模式 {SOLVER_PROFILE}，单例上限 {args.iterations} 步，阈值 {args.tol:g}。")
            for path in sorted(missing):
                print(f"[缺失] {path}", file=sys.stderr)
            return int(bool(missing))

        if sys.platform.startswith("linux"):
            import fcntl
            mode = fcntl.LOCK_SH if args.cluster_worker else fcntl.LOCK_EX
            fcntl.flock(manifest.fileno(), mode | fcntl.LOCK_NB)
        if args.extract_only:
            export_results(cases, set(), 0)
            return 0
        if args.recover_checkpoint:
            start = time.monotonic()
            recovered = [recover_checkpoint(case) for case in selected]
            export_results(cases, selected_ids, time.monotonic() - start)
            return int(not all(recovered))

        if not sys.platform.startswith("linux"):
            raise ValueError("Fluent 批处理入口需要 Linux")
        if args.gui == "on" and not os.environ.get("DISPLAY"):
            raise ValueError("DISPLAY 为空，请使用图形桌面/X11 会话，或指定 --gui off")
        binary = shutil.which(os.environ.get("FLUENT_BIN", "fluent"))
        if not binary:
            raise ValueError("找不到 Fluent，请配置 PATH 或 FLUENT_BIN")
        binary = str(Path(binary).resolve())
        signal.signal(signal.SIGHUP, signal.SIG_IGN if args.gui == "off" else interrupted)
        signal.signal(signal.SIGTERM, interrupted)
        start = time.monotonic()
        plot_notice = (f"on（每 {args.plot_every} 步）"
                       if args.gui == "on" and args.plot_coefficients == "on" else "off")
        print(f"[运行] 界面 {args.gui} | 六分量绘图 {plot_notice} | 并行 {args.nproc} 核"
              f" | 终端峰峰值 {args.monitor_coefficients}，每 {args.monitor_every} 步"
              " | 保存 solution.cas / solution.dat",
              flush=True)
        failed = []
        try:
            for i, case in enumerate(selected, 1):
                label = f"[{i}/{len(selected)}][工况 {case['index']}/{all_count}] {case['case_id']}"
                print(f"{label} | Ma {case['mach']:g} α {case['alpha_deg']:.4f}°"
                      f" β {case['beta_deg']:g}° | 累计 {duration(time.monotonic()-start)}", flush=True)
                with case_claim(case, args.cluster_worker) as acquired:
                    if not acquired or not run_case(case, settings, template, binary, args, label, start):
                        failed.append(case)
        except KeyboardInterrupt:
            if not args.cluster_worker:
                export_results(cases, selected_ids, time.monotonic() - start)
            return 130
        if not args.cluster_worker:
            export_results(cases, selected_ids, time.monotonic() - start)
        if failed:
            print(f"[批处理完成] 本次有 {len(failed)} 项失败或待核对，请查看结果表及算例日志。",
                  file=sys.stderr, flush=True)
        return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"[错误] {exc}")
