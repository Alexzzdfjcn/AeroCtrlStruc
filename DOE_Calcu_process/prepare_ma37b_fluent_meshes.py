#!/usr/bin/env python
"""为 MA37B 五状态工况表中的独立几何生成 Pointwise 外流场 CAS。"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from openpyxl import load_workbook


AERO_DIR = Path(__file__).resolve().parents[2] / "ModelDesign" / "Aerodynamic_calculation"
ROOT = AERO_DIR / "MA37B_Base_Fluent_Ma0p6_5states"
WORKBOOK = ROOT / "MA37B_Base_Fluent_Ma0p6_5states_conditions.xlsx"
TCLSH = Path(r"D:\Program Files\Cadence\FidelityPointwise2023.2.2\win64\bin\tclsh.exe")
WALLS = {
    "elev", "fuslage", "l_aileron", "l_m_wing", "l_tail",
    "l_wing", "r_aileron", "r_m_wing", "r_tail", "r_wing",
}
VARIANTS = ("Zero", "De_p15", "Da_p10", "De_m15")

# 来源：Aerodynamic_calculation/PW/MA37B.glf，坐标和长度均为 mm。
GLYPH = r'''
package require PWI_Glyph 8.23.2
lassign $argv input output
pw::Application reset

set importer [pw::Application begin GridImport]
$importer initialize -strict -type {ANSYS Fluent} $input
$importer setAttribute GridImportConditionData true
$importer read
$importer convert
$importer end

set skin [pw::Entity sort [pw::Grid getAll -type pw::Domain]]
set oldBlocks [pw::Grid getAll -type pw::Block]
if {[llength $skin] != 10 || [llength $oldBlocks] != 1} {
    error "Expected 10 imported wall domains and one original volume block"
}
set volume [pw::Application begin VolumeMesher $skin]
$volume setFarfieldLength {500000 100000}
$volume setFarfieldWidth {100000 100000}
$volume setFarfieldHeight {100000 100000}
$volume createGridEntities
$volume end

set outerBlocks {}
foreach block [pw::Grid getAll -type pw::Block] {
    if {[lsearch -exact $oldBlocks $block] < 0} { lappend outerBlocks $block }
}
if {[llength $outerBlocks] != 1} { error "Expected exactly one new external block" }
set outer [lindex $outerBlocks 0]

set solver [pw::Application begin UnstructuredSolver [list $outer]]
set layer [pw::TRexCondition getByName Isotropic]
$layer setAdaptation Off
$layer setConditionType Wall
$layer setName {Boundary Layer}
$layer setValue 10
set match [pw::TRexCondition create]
$match setName Out
$match setConditionType Match
$match setAdaptation On
set farfield {}
set trexFarfield {}
foreach side {xmin ymax xmax ymin zmin zmax} {
    set domain [pw::GridEntity getByName farfield-$side]
    set orientation [expr {$side eq "xmax" ? "Opposite" : "Same"}]
    lappend farfield [list $outer $domain]
    lappend trexFarfield [list $outer $domain $orientation]
}
$match apply $trexFarfield
$outer setUnstructuredSolverAttribute TRexMaximumLayers 100
$outer setUnstructuredSolverAttribute TRexFullLayers 1
$outer setUnstructuredSolverAttribute TRexPushAttributes True
$solver setStopWhenFullLayersNotMet true
$solver setAllowIncomplete true
$solver run Initialize
$solver end

set outBC [pw::BoundaryCondition create]
$outBC setName Out
$outBC setPhysicalType -usage CAE {Pressure Far Field}
$outBC apply $farfield

set exam [pw::Examine create BlockVolume]
$exam addEntity $outer
$exam examine
set minimum [$exam getMinimum]
puts "MA37B_MIN_CELL_VOLUME_MM3 $minimum"
if {$minimum <= 0} { error "Nonpositive cell volume in external block" }
$exam delete

# Select the external block explicitly. The imported interior block is not exported.
set exporter [pw::Application begin CaeExport [list $outer]]
if {![$exporter initialize -strict -type CAE $output] ||
    ![$exporter verify] || ![$exporter write]} {
    error "Fluent CAS export failed"
}
$exporter end
puts "MA37B_EXTERNAL_EXPORTED"
'''

ZONE = re.compile(rb"^\(45\s+\((\d+)\s+(\S+)\s+([^\s)]+)\)", re.M)
NODES = re.compile(rb"^\(10 \((\w+) (\w+) (\w+) 1 3\)\(", re.M)
FACES = re.compile(rb"^\(13 \((\w+) (\w+) (\w+) (\w+) (\w+)\)\(", re.M)
CELLS = re.compile(rb"^\(12 \(([0-9a-f]+) ([0-9a-f]+) ([0-9a-f]+) [^\n]+\)", re.M)


def cas_geometry(path: Path, *, external: bool):
    """读取 Pointwise ASCII CAS 的边界几何和体网格分区。"""
    raw = path.read_bytes()
    zones = {
        int(number): (kind.decode("ascii"), name.decode("ascii").lower())
        for number, kind, name in ZONE.findall(raw)
    }
    wall_names = {name for kind, name in zones.values() if kind == "wall"}
    farfield = [name for kind, name in zones.values() if kind == "pressure-far-field"]
    expected_farfield = ["out"] if external else []
    if wall_names != WALLS or farfield != expected_farfield:
        raise ValueError("壁面分区或 out 压力远场不符合预期")
    if len(zones) != 12 + int(external):
        raise ValueError("存在重复边界、额外流体区或异常分区")
    node_records = list(NODES.finditer(raw))
    if len(node_records) != 1:
        raise ValueError("需要单节点区的 Pointwise ASCII CAS")
    node_header = node_records[0]
    first_node, last_node = (int(value, 16) for value in node_header.groups()[1:])
    xyz = np.fromstring(raw[node_header.end():raw.index(b")", node_header.end())], sep=" ")
    if xyz.size != 3 * (last_node - first_node + 1) or not np.isfinite(xyz).all():
        raise ValueError("节点坐标不完整或非有限")
    xyz = xyz.reshape(-1, 3)

    cell_zones = [
        (int(zone, 16), int(end, 16) - int(start, 16) + 1)
        for zone, start, end in CELLS.findall(raw) if int(zone, 16)
    ]
    if (len(cell_zones) != 1 or cell_zones[0][1] <= 0
            or zones.get(cell_zones[0][0], ("", ""))[0] != "fluid"):
        raise ValueError("需要恰好一个包含体单元的流体区")

    wall_mesh = {}
    farfield_faces = 0
    for face in FACES.finditer(raw):
        index, lo, hi, boundary_type, face_type = (int(v, 16) for v in face.groups())
        kind, name = zones.get(index, ("", ""))
        if kind == "pressure-far-field" and boundary_type == 9:
            farfield_faces += hi - lo + 1
        if kind != "wall":
            continue
        if boundary_type != 3 or face_type not in (0, 3) or name in wall_mesh:
            raise ValueError(f"壁面 {name} 分区无效")
        records = raw[face.end():raw.index(b")", face.end())].splitlines()
        triangles = []
        for rec in records:
            values = rec.split()
            if not values:
                continue
            if face_type == 0:
                if values[0] != b"3":
                    raise ValueError(f"壁面 {name} 包含非三角面")
                values = values[1:]
            if len(values) != 5:
                raise ValueError(f"壁面 {name} 面元记录不完整")
            triangles.append([int(v, 16) - first_node for v in values[:3]])
        ids = np.asarray(triangles, dtype=np.int64)
        if len(ids) != hi - lo + 1 or len(ids) == 0 or ids.min() < 0 or ids.max() >= len(xyz):
            raise ValueError(f"壁面 {name} 面数或节点索引错误")
        # 按坐标匹配同名壁面，不依赖 Pointwise 重新编号后的面和节点顺序。
        points = np.round(xyz[ids], 5)
        sort_vertices = np.lexsort((points[:, :, 2], points[:, :, 1], points[:, :, 0]), axis=1)
        facets = np.take_along_axis(points, sort_vertices[:, :, None], axis=1).reshape(-1, 9)
        wall_mesh[name] = facets[np.lexsort(facets[:, ::-1].T)]
    if set(wall_mesh) != WALLS or (external and farfield_faces <= 0):
        raise ValueError("壁面或压力远场无有效面元")
    wedge_match = re.search(rb"Wedge cells\s*:\s*(\d+)", raw[:4096])
    wedges = int(wedge_match[1]) if wedge_match else 0
    stats = {
        "nodes": len(xyz), "cells": cell_zones[0][1], "prisms": wedges,
        "wall_faces": sum(len(rows) for rows in wall_mesh.values()),
        "farfield_faces": farfield_faces,
    }
    return wall_mesh, np.array([xyz.min(axis=0), xyz.max(axis=0)]), stats


def validate_mesh(source: Path, mesh: Path, log: Path):
    before, body_bounds, _ = cas_geometry(source, external=False)
    after, bounds, stats = cas_geometry(mesh, external=True)
    for name, facets in before.items():
        if not np.array_equal(facets, after[name]):
            raise ValueError(f"{name} 壁面坐标或三角面与源 CAS 不一致")
    center = body_bounds.mean(axis=0)
    expected_bounds = [center - [100000, 100000, 100000],
                       center + [500000, 100000, 100000]]
    if not np.allclose(bounds, expected_bounds, rtol=0, atol=1e-4):
        raise ValueError("远场尺寸或单位与 MA37B.glf 不一致")
    if stats["prisms"] <= 0:
        raise ValueError("外流场未生成 T-Rex 棱柱单元")
    transcript = log.read_text(encoding="utf-8", errors="replace")
    minimum = re.search(r"^MA37B_MIN_CELL_VOLUME_MM3 (\S+)", transcript, re.M)
    if minimum is None or "MA37B_EXTERNAL_EXPORTED" not in transcript:
        raise ValueError(f"缺少 Pointwise 完成标记或体积检查：{log}")
    minimum_volume = float(minimum[1])
    if not math.isfinite(minimum_volume) or minimum_volume <= 0:
        raise ValueError("Pointwise 最小单元体积检查未通过")
    stats["min_cell_volume_mm3"] = minimum_volume
    stats["pointwise_warnings"] = sum(line.startswith("Warning:") for line in transcript.splitlines())
    return stats


def read_jobs(workbook: Path):
    if not workbook.is_file():
        raise FileNotFoundError(f"找不到工况表：{workbook}")
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        rows = iter(book["构型清单"].values)
        columns = next(rows)
        wanted = ("外形序号", "几何状态", "原CAS来源", "外流场CAS相对路径 (mm)")
        missing = set(wanted).difference(columns)
        if missing:
            raise ValueError(f"构型清单缺少列：{', '.join(sorted(missing))}")
        indices = [columns.index(column) for column in wanted]
        jobs = {}
        targets = set()
        root = workbook.parent
        for row in rows:
            if not any(v is not None for v in row):
                continue
            geometry, variant, source_text, relative = (row[i] for i in indices)
            if type(geometry) is not int or geometry < 0 or variant not in VARIANTS:
                raise ValueError(f"无效构型或几何状态：{geometry}, {variant}")
            if not isinstance(source_text, str) or not isinstance(relative, str):
                raise ValueError(f"构型 {geometry}/{variant} 的 CAS 路径缺失")
            source, part = Path(source_text), Path(relative)
            target = (root / part).resolve()
            if (not source.is_absolute() or source.suffix.lower() != ".cas"
                    or part.is_absolute() or not target.is_relative_to(root)
                    or not target.name.endswith("_external.cas") or target == source.resolve()):
                raise ValueError(f"输入或输出路径无效：{source} -> {target}")
            key = (geometry, variant)
            if key in jobs or target in targets:
                raise ValueError(f"重复几何或目标文件：{key} -> {target}")
            jobs[key] = (source, target)
            targets.add(target)
        if not jobs:
            raise ValueError("构型清单为空")
        return jobs
    finally:
        book.close()


def pointwise_env():
    env = os.environ.copy()
    if os.name == "nt" and not env.get("CDS_LIC_FILE"):
        # 本机已有的 Windows Cadence 机器或用户环境，仅读取给子进程。
        import winreg

        locations = [
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (winreg.HKEY_LOCAL_MACHINE,
             r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ]
        for hive, location in locations:
            try:
                with winreg.OpenKey(hive, location) as key:
                    env["CDS_LIC_FILE"] = winreg.QueryValueEx(key, "CDS_LIC_FILE")[0]
                break
            except OSError:
                continue
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help="五状态工况表")
    parser.add_argument("--id", type=int, action="append", help="仅处理指定构型，可重复传入")
    parser.add_argument("--tclsh", type=Path, default=TCLSH, help="Pointwise 安装目录内的 tclsh.exe")
    parser.add_argument("--run", action="store_true", help="运行 Pointwise 网格生成，默认只列出任务")
    args = parser.parse_args()
    workbook = args.workbook.resolve()
    jobs = read_jobs(workbook)
    unknown = set(args.id or []) - {geometry for geometry, _ in jobs}
    if unknown:
        raise ValueError(f"表中没有构型：{sorted(unknown)}")
    selected = [(key, source, target) for key, (source, target) in jobs.items()
                if not args.id or key[0] in args.id]
    for key, source, target in selected:
        if not source.is_file():
            raise FileNotFoundError(f"{key} 缺少源 CAS：{source}")
        if not args.run:
            print(f"[计划] {source} -> {target}")
    print(f"[工况] {len(selected)} 份独立几何", flush=True)
    if not args.run:
        return 0
    if not args.tclsh.is_file():
        raise FileNotFoundError(f"找不到 Pointwise tclsh.exe：{args.tclsh}")

    results = workbook.parent / "results_analysis"
    results.mkdir(exist_ok=True)
    report = []
    env = pointwise_env()
    with tempfile.TemporaryDirectory(prefix="ma37b-pointwise-", dir=results) as temp:
        scratch = Path(temp)
        glyph = scratch / "external_mesh.glf"
        glyph.write_text(GLYPH, encoding="ascii")
        for index, (key, source, target) in enumerate(selected, 1):
            print(f"[{index}/{len(selected)}] 构型 {key[0]} / {key[1]}", flush=True)
            log = results / (target.stem + ".pointwise.log")
            entry = {"geometry_id": key[0], "variant": key[1],
                     "mesh": target.relative_to(workbook.parent).as_posix()}
            try:
                if target.exists():
                    entry.update(status="REUSED", **validate_mesh(source, target, log))
                else:
                    staging = scratch / target.name
                    with log.open("wb") as fp:
                        subprocess.run(
                            [str(args.tclsh.resolve()), str(glyph), str(source), str(staging)],
                            cwd=scratch, env=env, stdout=fp, stderr=subprocess.STDOUT,
                            check=True, timeout=360,
                        )
                    stats = validate_mesh(source, staging, log)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # 目标存在时不覆盖，Windows 下 rename 会报告冲突。
                    staging.rename(target)
                    entry.update(status="CREATED", **stats)
                print(f"  [{entry['status']}] {entry['cells']:,} cells, "
                      f"{entry['prisms']:,} prisms", flush=True)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                entry.update(status="FAILED", error=str(exc), log=log.name)
                print(f"  [失败] {exc}\n  日志：{log}", flush=True)
            report.append(entry)

    failed = sum(row["status"] == "FAILED" for row in report)
    summary = {"status": "MESHES_CHECKED" if not failed else "MESH_FAILURES",
               "workbook": workbook.name, "selected": len(selected),
               "failed": failed, "fluent_solver": "NOT_RUN", "meshes": report}
    (results / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[结束] {len(report) - failed}/{len(report)} 份通过，汇总：{results}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        raise SystemExit(1)
