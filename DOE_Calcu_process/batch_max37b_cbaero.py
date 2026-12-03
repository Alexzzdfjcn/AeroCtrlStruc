#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""通用 native MSH 项目的文本/GUI 初始化及 CBAERO 串行批处理；默认只检查，--run 才求解。"""

import argparse
import hashlib
import importlib.util
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

from max37b_common import DATA_DIR, DEFAULT_ROOT, number, record_stage

INSTALL = Path(r"D:\cbaero\CBAERO\cbaero605-cygwin")
ATTACHMENTS = (".stp", ".opt", ".adb2traj", ".flex.bat.new", ".cbtps")
AXES = ("Mach Number", "Dynamic Pressure (Bars)", "Angle of Attack", "Angle of SideSlip")
COEFFICIENTS = ("CFx", "CFy", "CFz", "CMx", "CMy", "CMz", "CLw", "CDw")
COMPONENTS = ("Pres", "Visc", "Totl")
STAGE = "CBAERO初始化与求解"


class NativeRunFailure(RuntimeError):
    """原生返回码或崩溃记录异常；与输入变动、超时和结果格式错误区分。"""


def read_control(path):
    text = Path(path).read_text(encoding="ascii")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    values = {}
    for label in ("FileType", "Sref", "Cref", "Bref", "X_cg", "Y_cg", "Z_cg", "scale",
                  "flotyp", "retm_c", "retm_t", "strm_line_dt", "Planet"):
        found = re.findall(r"(?m)^\s*" + label + r"\s*=\s*(\S+)\s*$", text)
        if len(found) != 1:
            raise ValueError(f"主控文件字段缺失或重复：{path} / {label}")
        values[label] = found[0] if label in ("FileType", "Planet") else number(found[0], label)
    if values["FileType"].lower() != "fast" or values["scale"] <= 0:
        raise ValueError(f"要求 native MSH、FileType=fast、scale>0：{path}")
    if any(values[key] < 0 for key in ("Sref", "Cref", "Bref")):
        raise ValueError(f"参考量不能为负：{path}")
    if values["flotyp"] not in (0, 1, 2, 3):
        raise ValueError(f"不支持的 flotyp：{path}")
    axes = []
    for label in AXES:
        if lines.count(label) != 1:
            raise ValueError(f"工况列表缺失或重复：{path} / {label}")
        index = lines.index(label)
        try:
            count = int(lines[index+1])
            entries = []
            cursor = index+2
            while len(entries) < count:
                entries.extend(number(word, label) for word in lines[cursor].split())
                cursor += 1
        except (IndexError, ValueError) as exc:
            raise ValueError(f"工况列表无效：{path} / {label}") from exc
        if count < 1 or len(entries) != count or len(set(entries)) != count:
            raise ValueError(f"工况列表长度无效或有重复值：{path} / {label}")
        axes.append(tuple(entries))
    if any(value <= 0 for axis in axes[:2] for value in axis):
        raise ValueError(f"Mach与动压列表必须为正值：{path}")
    if lines.count("Control Surfaces") != 1 or lines[lines.index("Control Surfaces")+1:] != ["0"]:
        raise ValueError(f"当前脚本仅处理零控制面设置：{path}")
    return values, tuple(axes)


def mesh_signature(path):
    words = Path(path).read_text(encoding="ascii").split()
    try:
        n, m, unused = map(int, words[:3])
        offset = 3+3*n
        if n < 3 or m < 1 or unused != 0 or len(words) != offset+5*m:
            raise ValueError("native MSH 长度或计数无效")
        if not all(math.isfinite(float(value)) for value in words[3:offset]):
            raise ValueError("存在非有限坐标")
        connectivity = tuple(map(int, words[offset:offset+3*m]))
        attributes = tuple(map(int, words[offset+3*m:]))
        if min(connectivity) < 1 or max(connectivity) > n:
            raise ValueError("三角形节点索引越界")
        if any(len(set(connectivity[i:i+3])) != 3 for i in range(0, len(connectivity), 3)):
            raise ValueError("存在退化三角形索引")
        signature = hashlib.sha256(" ".join(map(str, (*connectivity, *attributes))).encode("ascii")).digest()
        return n, m, signature
    except (ValueError, IndexError) as exc:
        raise ValueError(f"MSH 读取失败：{path}；{exc}") from exc


def validate_setup(text, count):
    """检查 native STP 的面元/分组结构，保留项目原有气动方法和参数。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    def position(label):
        if lines.count(label) != 1:
            raise ValueError(f"STP 区块缺失或重复：{label}")
        return lines.index(label)
    for label in ("HypersonicBodyMethod:", "HypersonicWingMethod:", "LowSpeedMethod:",
                  "Leading Edge Suction:", "Mangler Setting:"):
        matches = [line[len(label):].strip() for line in lines if line.startswith(label)]
        if len(matches) != 1:
            raise ValueError(f"STP 方法字段缺失或重复：{label}")
        number(matches[0], label)
    begin = position("Independent Panel Method flags:")+1
    groups = position("Surface IDs")
    flags = lines[begin:begin+count]
    if len(flags) != count or any(not number(value, "面元方法").is_integer() for value in flags):
        raise ValueError("STP 面元方法数组长度或整数格式无效")
    descriptors = lines[begin+count:groups]
    if not descriptors or not descriptors[0].isdigit():
        raise ValueError("STP 缺少有效的分组数量")
    ngroups = int(descriptors[0])
    if ngroups < 1 or len(descriptors) != 1+3*ngroups:
        raise ValueError("STP 分组数量与分组定义不一致")
    for offset in range(1, len(descriptors), 3):
        if not number(descriptors[offset], "分组ID").is_integer() or not number(descriptors[offset+2], "分组方法").is_integer():
            raise ValueError("STP 分组ID或分组方法不是整数")
    end = position("Base Triangles:")
    ids = lines[groups+1:end]
    if len(ids) != count or any(not number(value, "面元分组").is_integer() or float(value) < 0 for value in ids):
        raise ValueError("STP 面元分组数组与网格不匹配")
    controls = position("Control Surfaces:")
    if lines[controls+1] != "0":
        raise ValueError("当前入口支持主控文件中 Control Surfaces=0 的 native MSH 项目")


def read_tag_files(source, count):
    """读取同项目标签及其引用，校验数量/编号，不重建或重定义分区。"""
    folder, stem = source.parent/"TaggedRegions", source.stem
    if not folder.is_dir():
        raise FileNotFoundError(f"配置模板缺少 TaggedRegions：{folder}")
    queue = sorted(p for p in folder.iterdir() if p.is_file() and p.name.startswith(stem+".")
                   and p.suffix.lower() in (".tag", ".taglist", ".taglistgroup"))
    if not (folder/(stem+".ALL.taglist")).is_file():
        raise FileNotFoundError(f"配置模板缺少 {stem}.ALL.taglist：{folder}")
    data = {}
    while queue:
        path = queue.pop(0)
        if path.name in data:
            continue
        if path.resolve().parent != folder.resolve():
            raise ValueError(f"标签引用越界：{path}")
        content = path.read_bytes()
        lines = [line.split() for line in content.decode("ascii").splitlines() if line.strip()]
        if path.suffix.lower() == ".tag":
            words = content.split()
            try:
                declared = int(words[0])
                triangles = list(map(int, words[1:]))
            except (IndexError, ValueError) as exc:
                raise ValueError(f"标签格式无效：{path}") from exc
            if declared != len(triangles) or len(set(triangles)) != declared or any(v < 1 or v > count for v in triangles):
                raise ValueError(f"标签数量/编号无效或文件截断：{path}")
        elif path.suffix.lower() == ".taglist":
            for row in lines:
                if len(row) != 2 or not row[0].isdigit() or Path(row[1]).name != row[1] or "/" in row[1] or "\\" in row[1]:
                    raise ValueError(f"标签列表格式或引用无效：{path}")
                target = folder/(row[1] if row[1].endswith(".tag") else row[1]+".tag")
                words = target.read_bytes().split()
                if not words or int(words[0]) != int(row[0]):
                    raise ValueError(f"标签列表声明与标签文件数量不同：{path} -> {target}")
                queue.append(target)
        else:
            for row in lines:
                if len(row) != 1 or Path(row[0]).name != row[0] or "/" in row[0] or "\\" in row[0]:
                    raise ValueError(f"标签列表组引用无效：{path}")
                target = folder/(row[0] if row[0].endswith(".taglist") else row[0]+".taglist")
                queue.append(target)
        data[path.name] = content
    return data


def load_template(source):
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"缺少 STP 配置；请指定 --setup-template，或先用CBSETUP保存项目：{source}")
    signature = mesh_signature(source.with_suffix(".msh"))
    data = {suffix: source.with_suffix(suffix).read_bytes() for suffix in ATTACHMENTS
            if source.with_suffix(suffix).is_file()}
    validate_setup(data[".stp"].decode("ascii"), signature[1])
    return dict(source=source, signature=signature, data=data, tags=read_tag_files(source, signature[1]))


def gui_output_files(project):
    folder, name = project["input"].parent, project["input"].stem
    files = {folder/(name+suffix): None for suffix in ATTACHMENTS}
    for suffix in (".ALL.taglist", ".Aero.taglist", ".DefaultZone.taglist"):
        files[folder/"TaggedRegions"/(name+suffix)] = None
    return files


def auxiliary(project, template):
    folder, name = project["input"].parent, project["input"].stem
    old = template["source"].stem
    def renamed(filename):
        return name+filename[len(old):] if filename.startswith(old+".") else filename
    files = {folder/(name+suffix): data for suffix, data in template["data"].items()}
    for filename, data in template["tags"].items():
        suffix = Path(filename).suffix.lower()
        if suffix == ".taglist":
            data = "".join(f"{row[0]} {renamed(row[1])}\r\n"
                           for row in (line.split() for line in data.decode("ascii").splitlines() if line.strip())).encode("ascii")
        elif suffix == ".taglistgroup":
            data = "".join(renamed(line.strip())+"\r\n" for line in data.decode("ascii").splitlines() if line.strip()).encode("ascii")
        files[folder/"TaggedRegions"/renamed(filename)] = data
    # CBTPS中的项目标签引用按文件名替换；不替换STP或标签中的数值/物理组名。
    tps = folder/(name+".cbtps")
    if tps in files:
        files[tps] = re.sub(rb"(?<![A-Za-z0-9_.-])"+re.escape(old.encode("ascii"))+rb"\.(?=[A-Za-z_])",
                            lambda match: name.encode("ascii")+b".", files[tps])
    for target in files:
        if not target.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"附属文件路径越界：{target}")
    return files


def same_text(left, right):
    return left.decode("ascii").split() == right.decode("ascii").split()


def check_files(files, require_all=False):
    for path, data in files.items():
        if path.exists():
            if not path.is_file() or (data is not None and not same_text(path.read_bytes(), data)):
                raise FileExistsError(f"附属配置冲突或标签不完整，未覆盖：{path}")
        elif require_all:
            raise FileNotFoundError(f"初始化缺少文件：{path}")


def atomic_write(path, data):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=".cbaero_batch_", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        if temporary.read_bytes() != data:
            raise OSError(f"临时写入回读失败：{path}")
        retry_windows_io(lambda: temporary.replace(path), f"更新文件 {path}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_text(project, template):
    files = auxiliary(project, template)
    check_files(files)
    created = 0
    for path, data in files.items():
        if not path.exists():
            atomic_write(path, data)
            created += 1
    check_files(files, require_all=True)
    return "PREPARED" if created else "REUSED_CONFIGURATION"


def discover(root, template=None, init_mode="text", completed=None, exclude_dirs=()):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"项目根目录不存在：{root}")
    excluded = tuple((root / Path(value)).resolve() for value in exclude_dirs)
    if any(path == root or not path.is_relative_to(root) for path in excluded):
        raise ValueError("--exclude-dir 必须指定项目根目录内的子目录")
    inputs = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".cbaero"
                     and not any(p.resolve().is_relative_to(folder) for folder in excluded)),
                    key=lambda p: tuple(int(v) if v.isdigit() else v.lower() for v in re.split(r"(\d+)", str(p))))
    if not inputs:
        raise FileNotFoundError(f"未发现 .cbaero 项目：{root}")
    projects = []
    for path in inputs:
        if not path.resolve().is_relative_to(root) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", path.stem):
            raise ValueError(f"项目路径或名称不支持：{path}")
        mesh = path.with_suffix(".msh")
        if not mesh.is_file():
            raise FileNotFoundError(f"项目缺少同名 MSH：{mesh}")
        signature = mesh_signature(mesh)
        own_setup = path.with_suffix(".stp")
        chosen = template if template is not None else (load_template(own_setup) if own_setup.is_file() or init_mode != "gui" else None)
        if chosen is not None and signature != chosen["signature"]:
            raise ValueError(f"网格节点/面元数、连接顺序或面元属性与设置模板不一致：{mesh}")
        references, axes = read_control(path)
        project = dict(input=path, mesh=mesh, references=references, axes=axes, template=chosen, signature=signature)
        files = auxiliary(project, chosen) if chosen is not None else gui_output_files(project)
        check_files(files)
        generated = {".dat", ".adb", ".atl", ".axi", ".plt", ".gnu", ".psi", ".rad", ".shk", ".stg", ".str", ".stackdump"}
        conflicts = [p for p in path.parent.iterdir() if p.is_file() and
                     (p.suffix.lower() in generated or p.name.lower().endswith(".solver.log"))]
        if (path.parent/"DataBaseCases").exists():
            raise FileExistsError(f"项目保留有原生分发现场，未覆盖：{path.parent/'DataBaseCases'}")
        if conflicts:
            record = (completed or {}).get(path.relative_to(root).as_posix())
            if record is None:
                raise FileExistsError(f"项目已有求解结果或日志，未覆盖：{conflicts[0]}")
            verify_reusable_result(project, record)
            project["reused_record"] = record
        if init_mode == "gui" and not all(p.exists() for p in files):
            occupied = [p for p in (*files, path.with_suffix(".cbaero.old"), path.with_suffix(".cbsetup.log")) if p.exists()]
            if occupied:
                raise FileExistsError(f"GUI 初始化目标有部分配置/历史文件，未覆盖：{occupied[0]}")
        projects.append(project)
    return projects


def program(name, requested=None):
    result = str(requested) if requested else shutil.which(name) or str(INSTALL/"bin"/(name+".exe"))
    path = Path(result).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {name} 程序：{path}")
    return path


def child_environment(executable):
    env = os.environ.copy()
    for name in ("CBAERO_TABLES", "CB_LIC_FILE", "CB_BIN_DIR"):
        if not env.get(name) and os.name == "nt":
            import winreg
            for hive, key in ((winreg.HKEY_CURRENT_USER, "Environment"),
                              (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
                try:
                    with winreg.OpenKey(hive, key) as handle:
                        env[name] = os.path.expandvars(winreg.QueryValueEx(handle, name)[0])
                        break
                except OSError:
                    pass
    env["CBAERO_TABLES"] = env.get("CBAERO_TABLES") or str(executable.parent.parent/"tables")
    env["CB_LIC_FILE"] = env.get("CB_LIC_FILE") or str(executable.parent.parent/"license"/"cb_license.lic")
    env["CB_BIN_DIR"] = env.get("CB_BIN_DIR") or str(executable.parent)
    if not Path(env["CBAERO_TABLES"]).is_dir():
        raise FileNotFoundError(f"CBAERO_TABLES 不存在：{env['CBAERO_TABLES']}")
    if not Path(env["CB_LIC_FILE"]).is_file():
        raise FileNotFoundError(f"许可证路径 CB_LIC_FILE 不存在：{env['CB_LIC_FILE']}")
    if not Path(env["CB_BIN_DIR"]).is_dir():
        raise FileNotFoundError(f"CB_BIN_DIR 不存在：{env['CB_BIN_DIR']}")
    env["PATH"] = str(executable.parent)+os.pathsep+env.get("PATH", "")
    return env


def wait_until(test, deadline, label, process=None):
    while time.monotonic() < deadline:
        value = test()
        if value:
            return value
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"CBSETUP 提前退出，返回码 {process.returncode}：{label}")
        time.sleep(0.2)
    raise TimeoutError(f"CBSETUP 等待超时：{label}")


def stop_owned_process(process, tree=False):
    if process.poll() is None:
        if tree and os.name == "nt":
            # 日志工作进程拥有原生求解器；中断时一起结束本次进程树。
            killer = Path(os.environ.get("SystemRoot", r"C:\Windows"))/"System32"/"taskkill.exe"
            try:
                subprocess.run([str(killer), "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW, timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def require_unlocked_desktop():
    import win32gui
    title = win32gui.GetWindowText(win32gui.GetForegroundWindow()).casefold()
    if title in ("windows 默认锁屏界面", "windows default lock screen", "windows default lockscreen"):
        raise RuntimeError("Windows 桌面已锁定；请解锁后使用 GUI 模式。未发送鼠标或按键。")


def gui_round_trip(before, after, digits):
    # CBSETUP 用单精度保存部分字段，再按固定小数位输出；只接受这两种舍入。
    single = struct.unpack("<f", struct.pack("<f", before))[0]
    return after in (before, float(f"{before:.{digits}f}"), float(f"{single:.{digits}f}"))


def prepare_gui(project, template, executable, env, timeout=60):
    files = auxiliary(project, template) if template is not None else gui_output_files(project)
    check_files(files)
    if all(path.exists() for path in files):
        return "REUSED_CONFIGURATION"
    if any(path.exists() for path in files):
        raise FileExistsError(f"GUI 目标已有部分配置，未覆盖：{project['input'].parent}")
    import pyautogui
    import win32con
    import win32gui
    import win32process
    require_unlocked_desktop()
    inputfile = project["input"]
    original = inputfile.read_bytes()
    original_mesh = hashlib.sha256(project["mesh"].read_bytes()).digest()
    deadline = time.monotonic()+timeout
    with inputfile.with_suffix(".cbsetup.log").open("xb") as log:
        process = subprocess.Popen([str(executable), inputfile.stem], cwd=inputfile.parent, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            def find_window():
                require_unlocked_desktop()
                windows = []
                def collect(handle, unused):
                    if win32gui.IsWindowVisible(handle) and win32process.GetWindowThreadProcessId(handle)[1] == process.pid:
                        windows.append(handle)
                    return True
                win32gui.EnumWindows(collect, None)
                return windows[0] if len(windows) == 1 else None

            window = wait_until(find_window, deadline, "主窗口就绪", process)
            if win32gui.GetForegroundWindow() != window:
                win32gui.ShowWindow(window, win32con.SW_RESTORE)
                topmost = bool(win32gui.GetWindowLong(window, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOPMOST)
                flags = (win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE |
                         win32con.SWP_SHOWWINDOW | win32con.SWP_ASYNCWINDOWPOS)
                try:
                    win32gui.SetWindowPos(window, win32con.HWND_TOPMOST, 0, 0, 0, 0, flags)
                    left, top, right, bottom = win32gui.GetWindowRect(window)
                    point = (left+min(150, (right-left)//2), top+12)
                    def title_ready():
                        require_unlocked_desktop()
                        hit = win32gui.WindowFromPoint(point)
                        return bool(hit) and win32gui.GetAncestor(hit, win32con.GA_ROOT) == window
                    wait_until(title_ready, deadline, f"标题栏可见 {point}；目标窗口 {window}", process)
                    pyautogui.click(*point)
                finally:
                    if not topmost:
                        win32gui.SetWindowPos(window, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, flags)
            wait_until(lambda: win32gui.GetForegroundWindow() == window, deadline, "窗口获得焦点", process)
            require_unlocked_desktop()
            pyautogui.hotkey("ctrl", "s")
            previous, stable = None, 0
            def saved():
                nonlocal previous, stable
                require_unlocked_desktop()
                if not all(path.is_file() for path in files):
                    return False
                snapshot = tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in files)
                stable = stable+1 if snapshot == previous else 0
                previous = snapshot
                return stable >= 3
            wait_until(saved, deadline, "保存文件稳定", process)
            win32gui.PostMessage(window, win32con.WM_CLOSE, 0, 0)
            process.wait(timeout=max(0.1, deadline-time.monotonic()))
            if process.returncode != 0:
                raise RuntimeError(f"CBSETUP 未正常退出：{process.returncode}")
            saved_refs, saved_axes = read_control(inputfile)
            for key, value in project["references"].items():
                if isinstance(value, str):
                    valid = value.casefold() == saved_refs[key].casefold()
                else:
                    valid = gui_round_trip(value, saved_refs[key], 6)
                if not valid:
                    raise ValueError(f"CBSETUP 保存改变主控设置，超出打印舍入范围：{key} / {value!r} -> {saved_refs[key]!r}")
            for index, (before, after) in enumerate(zip(project["axes"], saved_axes)):
                digits = 8 if index == 1 else 3
                if len(before) != len(after) or any(not gui_round_trip(a, c, digits) for a, c in zip(before, after)):
                    raise ValueError(f"CBSETUP 保存改变工况列表：{AXES[index]}")
            check_files(files, require_all=True)
            if template is not None:
                validate_setup(inputfile.with_suffix(".stp").read_text(encoding="ascii"), template["signature"][1])
            else:
                project["template"] = load_template(inputfile.with_suffix(".stp"))
        finally:
            stop_owned_process(process)
            if not inputfile.is_file() or inputfile.read_bytes() != original:
                atomic_write(inputfile, original)
            if hashlib.sha256(project["mesh"].read_bytes()).digest() != original_mesh:
                raise RuntimeError(f"CBSETUP 改变了原始网格：{project['mesh']}")
    return "PREPARED"


def dat_reader():
    source = DATA_DIR/"CBAERO"/"extract_cbaero_coefficients.py"
    spec = importlib.util.spec_from_file_location("max37b_native_dat", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_dat


def read_results(project, reader=None):
    reader = reader or dat_reader()
    expected = set(product(*project["axes"]))
    results = {}
    for coefficient, component in product(COEFFICIENTS, COMPONENTS):
        path = project["input"].with_suffix(f".{coefficient}.{component}.dat")
        keys, values, issues = reader(path)
        if issues or len(keys) != len(expected):
            raise ValueError(f"结果格式/工况数量无效：{path}；{'; '.join(issues[:3])}")
        mapped = {}
        for key, value in values.items():
            match = tuple(next((x for x in axis if math.isclose(x, actual, rel_tol=5e-7, abs_tol=5e-10)), None)
                          for axis, actual in zip(project["axes"], key))
            if None in match or match in mapped or value is None or not math.isfinite(value):
                raise ValueError(f"结果工况不匹配、重复或数值无效：{path} / {key}")
            mapped[match] = value
        if mapped.keys() != expected:
            raise ValueError(f"结果工况缺失：{path}")
        results[coefficient, component] = mapped
    return results


def console_worker(executable, name, timeout, mode="direct"):
    """保持原生控制台标准流，在隔离的Python工作进程中采集日志。"""
    import ctypes
    from ctypes import wintypes as w
    import subprocess
    import sys
    import time

    class COORD(ctypes.Structure):
        _fields_ = [("X", w.SHORT), ("Y", w.SHORT)]
    class RECT(ctypes.Structure):
        _fields_ = [("Left", w.SHORT), ("Top", w.SHORT), ("Right", w.SHORT), ("Bottom", w.SHORT)]
    class INFO(ctypes.Structure):
        _fields_ = [("size", COORD), ("cursor", COORD), ("attributes", w.WORD),
                    ("window", RECT), ("maximum", COORD)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.AttachConsole.argtypes, k.AttachConsole.restype = [w.DWORD], w.BOOL
    k.FreeConsole.argtypes, k.FreeConsole.restype = [], w.BOOL
    k.CreateFileW.argtypes = [w.LPCWSTR,w.DWORD,w.DWORD,w.LPVOID,w.DWORD,w.DWORD,w.HANDLE]
    k.CreateFileW.restype = w.HANDLE
    k.CloseHandle.argtypes, k.CloseHandle.restype = [w.HANDLE], w.BOOL
    k.GetConsoleScreenBufferInfo.argtypes, k.GetConsoleScreenBufferInfo.restype = [w.HANDLE,ctypes.POINTER(INFO)], w.BOOL
    k.ReadConsoleOutputCharacterW.argtypes = [w.HANDLE,w.LPWSTR,w.DWORD,COORD,ctypes.POINTER(w.DWORD)]
    k.ReadConsoleOutputCharacterW.restype = w.BOOL
    k.SetConsoleScreenBufferSize.argtypes, k.SetConsoleScreenBufferSize.restype = [w.HANDLE,COORD], w.BOOL

    from cbaero_native_compat import SearchPointerGuard, supported
    exe, seconds = str(executable), float(timeout)
    guarded = mode == "direct" and supported(executable)
    startup = subprocess.STARTUPINFO()
    startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    k.FreeConsole()
    command = [exe, "-mp", "2", name] if mode == "cases" else [exe, name]
    flags = subprocess.CREATE_NEW_CONSOLE | (0x00000002 if guarded else 0)  # DEBUG_ONLY_THIS_PROCESS
    process = subprocess.Popen(command,startupinfo=startup,creationflags=flags)
    guard = SearchPointerGuard(process) if guarded else None
    attached, output = False, None
    try:
        until = time.monotonic()+min(5.0,seconds)
        while time.monotonic() < until:
            if guard is not None:
                guard.pump(0)
            if k.AttachConsole(process.pid):
                attached = True
                break
            if process.poll() is not None:
                break
            time.sleep(0.01)
        if not attached:
            raise RuntimeError(f"AttachConsole failed: {ctypes.get_last_error()}, exit={process.poll()}")
        output = k.CreateFileW("CONOUT$",0xC0000000,3,None,3,0,None)
        if output == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        info = INFO()
        if not k.GetConsoleScreenBufferInfo(output,ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        k.SetConsoleScreenBufferSize(output,COORD(info.size.X,30000))
        code = guard.wait(seconds) if guard is not None else process.wait(timeout=seconds)
    finally:
        if guard is not None:
            guard.terminate()
        stop_owned_process(process, tree=True)
        if output and output != ctypes.c_void_p(-1).value:
            info = INFO()
            if k.GetConsoleScreenBufferInfo(output,ctypes.byref(info)):
                width = info.size.X
                count = width*min(info.cursor.Y+1,info.size.Y)
                buffer = ctypes.create_unicode_buffer(count+1)
                read = w.DWORD()
                if k.ReadConsoleOutputCharacterW(output,buffer,count,COORD(0,0),ctypes.byref(read)):
                    text = "".join(buffer[:read.value])
                    sys.stdout.write("\n".join(text[i:i+width].rstrip() for i in range(0,len(text),width))+"\n")
                    sys.stdout.flush()
            k.CloseHandle(output)
        if attached:
            k.FreeConsole()
    return code


def native_case_inputs(project):
    """为原生 -mp 分发补齐目录/STP；Windows 发行包的 mkdir/cp 不能可靠执行。"""
    path = project["input"]
    work = (path.parent/"DataBaseCases").resolve()
    if work.parent != path.parent.resolve() or work.exists():
        raise FileExistsError(f"原生分发工作目录已存在或越界，未覆盖：{work}")
    setup = path.with_suffix(".stp")
    if not setup.is_file():
        raise FileNotFoundError(f"原生分发缺少 STP：{setup}")
    work.mkdir()
    for index in range(1, math.prod(map(len, project["axes"]))+1):
        folder = work/f"Case.{index}"
        folder.mkdir()
        for source in (setup, path.with_suffix(".cor")):
            if source.is_file():
                shutil.copy2(source, folder/source.name)
    return work


def verify_native_cases(project, work, reader=None):
    """核对每个分发子算例，防止仅父进程合并成功掩盖子算例失败。"""
    merged = read_results(project, reader)
    expected = set(product(*project["axes"]))
    seen = set()
    for index in range(1, len(expected)+1):
        base = work/f"Case.{index}"/project["input"].name
        case_key = None
        for coefficient, component in product(COEFFICIENTS, COMPONENTS):
            table = base.with_suffix(f".{coefficient}.{component}.dat")
            lines = [line.strip() for line in table.read_text(encoding="ascii").splitlines() if line.strip()]
            # 原生分发中间表保留全局Beta槽位，未使用槽位可重复；仅首行属于本子工况。
            if tuple(map(int, lines[1].split())) != (1, 1, 1, len(project["axes"][3])):
                raise ValueError(f"原生子算例表尺寸不符：{table}")
            row = tuple(number(word, "原生子工况") for word in lines[lines.index("Function Data:")+2].split())
            if len(row) != 5:
                raise ValueError(f"原生子算例数据行无效：{table}")
            matched = tuple(next((x for x in axis if math.isclose(x, value, rel_tol=5e-7, abs_tol=5e-10)), None)
                            for axis, value in zip(project["axes"], row[:4]))
            if None in matched or (case_key is not None and matched != case_key):
                raise ValueError(f"原生子算例工况不匹配：{table}")
            case_key = matched
            if not math.isclose(row[4], merged[coefficient, component][matched], rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"原生子算例与合并系数不一致：{table}")
        if case_key in seen:
            raise ValueError(f"原生子算例工况重复：{base.parent}")
        seen.add(case_key)
        if not base.with_suffix(".adb").is_file() or base.with_suffix(".adb").stat().st_size == 0:
            raise ValueError(f"原生子算例缺少 ADB：{base.parent}")
    if seen != expected:
        raise ValueError(f"原生子算例工况不完整：{work}")
    adb = project["input"].with_suffix(".adb")
    if not adb.is_file() or adb.stat().st_size == 0:
        raise ValueError(f"原生合并未生成 ADB：{adb}")


def verify_solver_outputs(project, reader=None, mode="direct"):
    path = project["input"]
    work = path.parent/"DataBaseCases"
    if list(path.parent.glob("*.stackdump")) or (work.exists() and list(work.rglob("*.stackdump"))):
        raise NativeRunFailure(f"存在 stackdump 崩溃记录：{path.parent}")
    text = path.with_suffix(".solver.log").read_text(encoding="utf-8", errors="replace")
    marker = r"Multiprocessor run took:\s*\d" if mode == "cases" else r"Total [Ss]olution Time:\s*\d"
    if not re.search(marker, text):
        raise RuntimeError(f"日志缺少正常结束标记：{path.with_suffix('.solver.log')}")
    read_results(project, reader)
    if "[native_compat] TRI_LOCATE pointer table initialized" in text:
        project["native_compat"] = "search_pointer_initialization_v605"
    elif "[native_compat] guard armed; no search pointer table allocation reached" in text:
        project["native_compat"] = "search_pointer_guard_v605_no_allocation"
    adb = path.with_suffix(".adb")
    if not adb.is_file() or adb.stat().st_size == 0:
        raise FileNotFoundError(f"求解结果缺少有效 ADB：{adb}")


def merge_native_panel_fields(project, work):
    """补齐原生-mp遗漏的面元辅助场；各子文件只有首个Beta槽位属于当前工况。"""
    path = project["input"]
    count = math.prod(map(len, project["axes"]))
    block_size = 4*mesh_signature(project["mesh"])[1]
    for suffix in (".rad", ".psi", ".shk", ".axi"):
        sources = [work/f"Case.{i}"/(path.stem+suffix) for i in range(1, count+1)]
        if not any(source.exists() for source in sources):
            continue
        blocks = []
        header = struct.pack("<i", -123789456)
        for source in sources:
            data = source.read_bytes()
            if data[:4] != header or len(data) != 4+block_size*len(project["axes"][3]):
                raise ValueError(f"原生面元辅助场格式/长度无效：{source}")
            blocks.append(data[4:4+block_size])
        atomic_write(path.with_suffix(suffix), header+b"".join(blocks))


def verify_reusable_result(project, record):
    """显式 --resume 才复用；旧成功记录、输入时间关系和原生输出必须同时有效。"""
    path = project["input"]
    if record.get("state") != "OUTPUT_CHECKS_PASSED" or record.get("native_exit_code") != 0:
        raise FileExistsError(f"已有结果没有正常求解完成记录，保留现场：{path.parent}")
    axes = project["axes"]
    saved_axes = [record.get("mach"), record.get("q_bar"), record.get("alpha_deg"), record.get("beta_deg")]
    for axis, saved in zip(axes, saved_axes):
        saved = saved if isinstance(saved, list) else [saved]
        if len(axis) != len(saved) or any(not math.isclose(value, number(old, "已完成工况"), rel_tol=1e-12, abs_tol=1e-12)
                                           for value, old in zip(axis, saved)):
            raise ValueError(f"已有结果与当前工况不一致，不能续算复用：{path}")
    if record.get("case_count") != math.prod(map(len, axes)):
        raise ValueError(f"已有结果工况数量不一致：{path}")
    for key in ("Sref", "Cref", "Bref", "X_cg", "Y_cg", "Z_cg", "scale"):
        old = number(record.get("references", {}).get(key), f"已完成参考量/{key}")
        if not math.isclose(old, project["references"][key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"已有结果与当前参考量不一致：{path} / {key}")
    log = path.with_suffix(".solver.log")
    if not log.is_file():
        raise FileNotFoundError(f"已有完成记录缺少求解日志：{log}")
    for source in (path, project["mesh"], path.with_suffix(".stp"), path.with_suffix(".cor")):
        if source.is_file() and source.stat().st_mtime_ns > log.stat().st_mtime_ns:
            raise ValueError(f"输入晚于求解日志，不能复用旧结果：{source}")
    verify_solver_outputs(project, mode=record.get("solver_mode", "direct"))


def select_solver_mode(project, requested="auto"):
    if requested == "auto":
        # 本机6.0.5的搜索指针表兼容层保护direct；-mp子进程不在其保护范围内。
        # 不再按Mach优先启动cases，避免完整计算后析构崩溃，再重复求解全部工况。
        return "direct"
    return requested


def known_cleanup_failure(project, reader=None):
    """只识别本机6.0.5已定位的TRI_LOCATE析构异常，且必须已有完整结果。"""
    path = project["input"]
    text = path.with_suffix(".solver.log").read_text(encoding="utf-8", errors="replace")
    if "CBAERO v6.0.5" not in text or not re.search(r"(?:Total [Ss]olution Time:|Multiprocessor run took:)\s*\d", text):
        return False
    dumps = list(path.parent.glob("*.stackdump"))
    work = path.parent/"DataBaseCases"
    if work.exists():
        dumps.extend(work.rglob("*.stackdump"))
    if not any("100510E26" in dump.read_text(encoding="utf-8", errors="replace").upper() for dump in dumps):
        return False
    try:
        read_results(project, reader)
        return path.with_suffix(".adb").is_file() and path.with_suffix(".adb").stat().st_size > 0
    except (OSError, ValueError):
        return False


def archive_solver_attempt(project, previous_names, mode):
    """仅归档本次失败尝试新产生的文件，保留全部原输入和既有文件。"""
    root = project["input"].parent.resolve()
    targets = [p for p in root.iterdir() if p.name not in previous_names and p.name != "results_analysis"
               and (p.is_file() or p.name == "DataBaseCases")]
    archive = (root/"results_analysis"/"solver_attempts"/mode).resolve()
    if not archive.is_relative_to(root) or archive.exists():
        raise FileExistsError(f"重试归档已存在或越界，保留失败现场：{archive}")
    for source in targets:
        if source.resolve().parent != root or (archive/source.name).resolve().parent != archive:
            raise ValueError(f"重试归档路径越界：{source}")
        if (archive/source.name).exists():
            raise FileExistsError(f"重试归档目标已存在，未覆盖：{archive/source.name}")
    archive.mkdir(parents=True)
    moved = []
    try:
        for source in targets:
            target = archive/source.name
            move_archive_entry(source, target)
            moved.append((source, target))
    except (OSError, ValueError, RuntimeError) as error:
        # 同一尝试内已移动的文件回到原位，避免第二次启动遇到半归档现场。
        try:
            for source, target in reversed(moved):
                if source.exists():
                    raise FileExistsError(f"回滚位置已存在，未覆盖：{source}")
                move_archive_entry(target, source)
            if not any(archive.iterdir()):
                retry_windows_io(archive.rmdir, "移除空的未完成归档目录")
        except (OSError, ValueError, RuntimeError) as rollback_error:
            raise RuntimeError(f"归档失败且回滚未完成，保留现场：{archive}；原错误：{error}；回滚错误：{rollback_error}") from error
        raise
    note = root/"results_analysis"/"文件说明.txt"
    if not note.exists():
        atomic_write(note, "solver_attempts/：自动重试前识别出的原生退出析构异常现场；当前项目目录保留最终求解结果。\n".encode("utf-8"))
    return archive


def move_archive_entry(source, target, merge=False):
    """目录监听可能禁止整体重命名；按子项移动，并仅删除已搬空的目录。"""
    if source.is_symlink() or source.resolve() != source.absolute() or target.is_symlink():
        raise ValueError(f"归档不跟随链接或重解析目录：{source}")
    if target.exists() and not (merge and source.is_dir() and target.is_dir()):
        raise FileExistsError(f"归档目标已存在，未覆盖：{target}")
    if not source.is_dir():
        retry_windows_io(lambda: source.rename(target), f"移动 {source.name}")
        return
    if not target.exists():
        try:
            source.rename(target)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
        print(f"  [逐项归档] {source.name} 受目录监听占用，保留全部内容后移除空目录", flush=True)
        target.mkdir()
    moved = []
    try:
        for child in list(source.iterdir()):
            destination = target/child.name
            move_archive_entry(child, destination)
            moved.append((child, destination))
        retry_windows_io(source.rmdir, f"移除已归档的空目录 {source.name}")
    except (OSError, ValueError, RuntimeError) as error:
        try:
            for original, archived in reversed(moved):
                move_archive_entry(archived, original, merge=True)
            if not any(target.iterdir()):
                retry_windows_io(target.rmdir, f"回滚空目录 {target.name}")
        except (OSError, ValueError, RuntimeError) as rollback_error:
            raise RuntimeError(f"逐项归档回滚未完成，源和归档均保留：{source}；{target}；{error}；{rollback_error}") from error
        raise


def retry_windows_io(operation, description, seconds=10.0):
    """原生子进程/索引器释放句柄可能稍迟；不修改ACL或忽略最终失败。"""
    deadline = time.monotonic()+seconds
    reported = False
    while True:
        try:
            return operation()
        except OSError as error:
            remaining = deadline-time.monotonic()
            if getattr(error, "winerror", None) not in (5, 32, 33) or remaining <= 0:
                raise
            if not reported:
                print(f"  [等待文件释放] {description}；最多等待 {seconds:g} 秒", flush=True)
                reported = True
            time.sleep(min(0.25, remaining))


def run_solver(project, executable, env, timeout=3600, reader=None, mode="auto"):
    primary = select_solver_mode(project, mode)
    modes = [primary]
    if mode == "auto":
        modes.append("cases" if primary == "direct" else "direct")
    started = time.monotonic()
    for index, chosen in enumerate(modes):
        budget = timeout if index == 0 else timeout-(time.monotonic()-started)
        if budget <= 0:
            raise TimeoutError("CBAERO项目总时间已达到上限，未启动另一种运行方式")
        previous_names = {p.name for p in project["input"].parent.iterdir()}
        print(f"  [运行方式] {chosen}" + ("（自动选择）" if mode == "auto" else ""), flush=True)
        try:
            _run_solver_once(project, executable, env, budget, reader, chosen)
            project["solver_mode_used"] = chosen
            return round(time.monotonic()-started, 3)
        except NativeRunFailure as error:
            if index+1 == len(modes) or not known_cleanup_failure(project, reader):
                raise
            archive = archive_solver_attempt(project, previous_names, chosen)
            project.setdefault("solver_attempts", []).append(dict(mode=chosen, error=str(error),
                archive=str(archive.relative_to(project["input"].parent.resolve()))))
            print(f"  [受控重试] 已识别退出析构异常，现场保存在 {archive}；改用 {modes[index+1]} 重新求解并验收", flush=True)


def _run_solver_once(project, executable, env, timeout=3600, reader=None, mode="direct"):
    path = project["input"]
    original = path.read_bytes(), hashlib.sha256(project["mesh"].read_bytes()).digest()
    logpath = path.with_suffix(".solver.log")
    started = time.monotonic()
    work = None
    with logpath.open("xb") as log:
        if mode == "cases":
            work = native_case_inputs(project)
        if os.name == "nt":
            command = [sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()),
                       "--_console-worker", str(executable), path.stem, str(timeout), mode]
            flags = subprocess.CREATE_NO_WINDOW
        else:
            command = [str(executable), "-mp", "2", path.stem] if mode == "cases" else [str(executable), path.stem]
            flags = 0
        process = subprocess.Popen(command, cwd=path.parent, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            while process.poll() is None:
                elapsed = time.monotonic()-started
                if elapsed >= timeout+(15 if os.name == "nt" else 0):
                    raise TimeoutError(f"CBAERO 超过 {timeout:g} 秒；日志：{logpath}")
                try:
                    process.wait(timeout=min(20, timeout+(15 if os.name == "nt" else 0)-elapsed))
                except subprocess.TimeoutExpired:
                    print(f"  [求解中] {path.stem}；已运行 {time.monotonic()-started:.0f} 秒", flush=True)
            if process.returncode != 0:
                raise NativeRunFailure(f"CBAERO 返回码 {process.returncode}；日志：{logpath}")
        finally:
            stop_owned_process(process, tree=os.name == "nt")
            after = path.read_bytes(), hashlib.sha256(project["mesh"].read_bytes()).digest()
            if original != after:
                raise RuntimeError(f"求解器改变了原始主控文件或网格：{path.parent}")
    verify_solver_outputs(project, reader, mode)
    if work is not None:
        verify_native_cases(project, work, reader)
        merge_native_panel_fields(project, work)
        if work.resolve().parent != path.parent.resolve() or work.name != "DataBaseCases":
            raise ValueError(f"原生分发目录越界，停止清理：{work}")
        retry_windows_io(lambda: shutil.rmtree(work), "清理已验收的分发工作目录")
    return round(time.monotonic()-started, 3)


def save_summary(root, template, mode, records, state, error=None, solver=None):
    report = root/"results_analysis"
    content = dict(stage=STAGE, state=state, init_mode=mode, setup_template=str(template["source"]) if template else None,
                   reference_units="SI (m, m2); mesh coordinates use each project scale", solver_executable=str(solver) if solver else None,
                   runtime="hidden_console_capture" if os.name == "nt" else "direct_stdio", scope="沿用各项目主控及已保存或显式指定的配置；不表示气动方法/工程精度验证",
                   projects=records, error=error)
    atomic_write(report/"analysis_summary.json", (json.dumps(content, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))
    atomic_write(report/"文件说明.txt", "analysis_summary.json：本次CBAERO初始化/求解状态、项目工况数量、运行方式、日志路径和失败原因。\n求解日志在各项目目录的同名.solver.log；仅显式--resume时复用有正常完成记录且重新验收通过的结果。\n".encode("utf-8"))
    lines = [
        f"状态：{state}；入口：{Path(__file__).resolve()}；初始化模式：{mode}",
        f"配置来源：{template['source'] if template else '各项目自己的同名STP及标签'}；主控工况、参考量、scale和MSH沿用各项目输入",
        f"项目数：{len(records)}；工况数：{sum(record['case_count'] for record in records)}；默认串行、原有求解设置",
        f"当前记录：通过 {sum(row['state'] == 'OUTPUT_CHECKS_PASSED' for row in records)}；失败 {sum(row['state'] == 'FAILED' for row in records)}；未运行 {sum(row['state'] == 'NOT_RUN' for row in records)}；本次复用 {sum(bool(row.get('reused')) for row in records)}",
        "执行顺序：检查输入/冲突 -> 初始化 -> auto优先direct（已核实本机版本启用搜索表兼容层） -> 仅已识别退出析构异常可归档后单次改路重试 -> 原生输出验收",
        f"求解器：{solver if solver else '本次未启动'}；Windows采用独立隐藏控制台，隔离工作进程采集原生输出",
        "各项目原生结果及日志保留原目录；本次未列出的其它已有目录未参与；历史Sculptor完成记录不修改",
        f"本次状态与必要工况信息：{report/'analysis_summary.json'}；不表示气动方法或工程精度验收",
        f"失败原因：{error}" if error else "本次无失败记录",
    ]
    retry_windows_io(lambda: record_stage(root, STAGE, lines), f"更新任务说明 {root/'任务说明.txt'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--exclude-dir", type=Path, action="append", default=[],
                        help="排除根目录下的指定子目录，可重复；相对路径基于 --root")
    parser.add_argument("--setup-template", type=Path, help="可选：同拓扑项目的已保存STP；省略时复用各项目自己的STP")
    parser.add_argument("--init-mode", choices=("text", "gui"), default="text")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare-only", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--cbaero", type=Path)
    parser.add_argument("--cbsetup", type=Path)
    parser.add_argument("--gui-timeout", type=float, default=60)
    parser.add_argument("--solver-timeout", type=float, default=3600)
    parser.add_argument("--solver-mode", choices=("auto", "cases", "direct"), default="auto",
                        help="默认auto：所有Mach/工况数量均优先direct；仅已识别退出析构异常单次改用cases复核；显式模式不自动重试")
    parser.add_argument("--resume", action="store_true", help="重新验收并复用本批已正常完成的项目；不覆盖失败现场")
    args = parser.parse_args(argv)
    records, active, started, solver = [], None, False, None
    try:
        if not math.isfinite(args.gui_timeout) or not math.isfinite(args.solver_timeout) or min(args.gui_timeout, args.solver_timeout) <= 0:
            raise ValueError("超时秒数必须为正的有限数值")
        template = load_template(args.setup_template) if args.setup_template else None
        root = args.root.resolve()
        previous_file = root/"results_analysis"/"analysis_summary.json"
        previous = {}
        if args.resume and previous_file.is_file():
            previous_data = json.loads(previous_file.read_text(encoding="utf-8"))
            if previous_data.get("stage") != STAGE:
                raise FileExistsError(f"续算状态属于其它任务，未覆盖：{previous_file}")
            previous = {row["project"].replace("\\", "/"): row for row in previous_data["projects"]}
        projects = discover(root, template, args.init_mode, previous if args.resume else None, args.exclude_dir)
        print(f"[检查] {len(projects)} 个项目；设置来源：{template['source'] if template else '各项目已有配置'}", flush=True)
        records = [dict(project=str(p['input'].relative_to(root)), case_count=math.prod(map(len, p['axes'])),
                        state="NOT_RUN", mach=p['axes'][0][0] if len(p['axes'][0]) == 1 else list(p['axes'][0]),
                        q_bar=p['axes'][1][0] if len(p['axes'][1]) == 1 else list(p['axes'][1]),
                        setup_source=str(p['template']['source']) if p['template'] else "CBSETUP新建本项目配置",
                        alpha_deg=list(p['axes'][2]), beta_deg=list(p['axes'][3]),
                        references={key: p['references'][key] for key in ("Sref", "Cref", "Bref", "X_cg", "Y_cg", "Z_cg", "scale")}) for p in projects]
        for project, record in zip(projects, records):
            if "reused_record" in project:
                record.clear()
                record.update(project["reused_record"])
                record["solver_mode"] = record.get("solver_mode", "direct")
                record["reused"] = True
            else:
                record["solver_mode"] = select_solver_mode(project, args.solver_mode)
            print(f"  {record['project']}；{record['case_count']} 个工况" + ("；已重新验收，可复用" if record.get("reused") else ""), flush=True)
        if not args.prepare_only and not args.run:
            print("[完成] 只检查，未写入配置、状态说明或启动程序。", flush=True)
            return 0
        summary = root/"results_analysis"/"analysis_summary.json"
        if summary.exists() and json.loads(summary.read_text(encoding="utf-8")).get("stage") != STAGE:
            raise FileExistsError(f"结果说明属于其它任务，未覆盖：{summary}")
        solver = program("cbaero", args.cbaero) if args.run else None
        setup = program("cbsetup", args.cbsetup) if args.init_mode == "gui" else None
        env = child_environment(solver or setup) if solver or setup else None
        reader = dat_reader() if args.run else None
        started = True
        for index, (project, record) in enumerate(zip(projects, records), 1):
            if record.get("reused"):
                print(f"[{index}/{len(projects)}] 复用已验收结果 {project['input'].stem}", flush=True)
                continue
            active = record
            print(f"[{index}/{len(projects)}] 初始化 {project['input'].stem}", flush=True)
            record['state'] = "INITIALIZING"
            record['initialization'] = prepare_text(project, project["template"]) if args.init_mode == "text" else prepare_gui(project, project["template"], setup, env, args.gui_timeout)
            record['state'] = "PREPARED"
            print(f"  [配置] {record['initialization']}", flush=True)
            if args.run:
                record['state'] = "SOLVING"
                record['solver_log'] = str(project['input'].with_suffix('.solver.log').relative_to(root))
                record['elapsed_seconds'] = run_solver(project, solver, env, args.solver_timeout, reader, args.solver_mode)
                record['solver_mode'] = project.get('solver_mode_used', record['solver_mode'])
                if project.get("solver_attempts"):
                    record['solver_attempts'] = project['solver_attempts']
                record['native_exit_code'] = 0
                if project.get('native_compat'):
                    record['native_compat'] = project['native_compat']
                record['state'] = "OUTPUT_CHECKS_PASSED"
                print(f"  [通过] {record['case_count']} 个工况；{record['elapsed_seconds']:.1f} 秒", flush=True)
            active = None
            save_summary(root, template, args.init_mode, records, "RUNNING", solver=solver)
        state = "OUTPUT_CHECKS_PASSED" if args.run else "PREPARED_NOT_RUN"
        save_summary(root, template, args.init_mode, records, state, solver=solver)
        print(f"[完成] {state}；{len(projects)} 个项目、{sum(r['case_count'] for r in records)} 个工况", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        error = str(exc) or "用户中断"
        if started:
            if active is not None:
                active['failure_stage'] = active['state']
                active['state'] = "FAILED"
                active['error'] = error
                if project.get("solver_attempts"):
                    active['solver_attempts'] = project['solver_attempts']
            try:
                save_summary(root, template, args.init_mode, records, "FAILED", error, solver=solver)
            except Exception as report_error:
                print(f"[错误] 状态说明保存失败：{report_error}", file=sys.stderr)
        print(f"[错误] CBAERO 批处理停止：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) in (5, 6) and sys.argv[1] == "--_console-worker":
        sys.exit(console_worker(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] if len(sys.argv) == 6 else "direct"))
    sys.exit(main())
