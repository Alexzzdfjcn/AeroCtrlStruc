#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Low AR参考状态与Ma0.6 Fast Panel正侧滑5度增量；默认仅后处理。"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import json
import math
from pathlib import Path
import posixpath
import re
import struct
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
from openpyxl import load_workbook

import batch_max37b_cbaero as batch
import build_max37b_aero_coefficients as model
import ma37b_base_workflow as base
from extract_cbaero_coefficients import calculate_alpha_trim, COEFFICIENTS, match_key
from extract_max37b_delta_coefficients import book_matches, write_book
from max37b_common import DATA_DIR, record_stage
from prepare_ma37b_base_cbaero import write_content

STAGE = "MA37B_LOWAR_FASTPANEL_BETA_V1"
DEFAULT_ROOT = DATA_DIR/"MA37B_Base_FastPanel_Beta_Ma0p6"
REFERENCE = Path(r"E:\Downloads\MA37B_DOE_Base_1\H10km_Ma0p6_fast panel\MA37B_DOE_Base_1_H10km_Ma0p6.stp")
BETA_DEG = 5.0


def read_sheets(path):
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        result = []
        for sheet in book:
            rows = list(sheet.values)
            result.append(dict(name=sheet.title, headers=list(rows[0]), rows=[list(r) for r in rows[1:]]))
        return result
    finally:
        book.close()


def table(sheets, name):
    sheet = next(s for s in sheets if s["name"] == name)
    return [dict(zip(sheet["headers"], row)) for row in sheet["rows"]]


def mesh_points(path):
    words = Path(path).read_text(encoding="ascii").split()
    count = int(words[0])
    return np.array(words[3:3+3*count], dtype=float).reshape(3, count).T


def mapped_wakes(text, source, target):
    """沿用户参考算例的+X尾迹条带，将锚点对应到同拓扑外形的实际表面节点。"""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "Wake Nodes:")+1
    count = int(lines[start])
    if count <= 0 or source.shape != target.shape:
        raise ValueError("Fast Panel参考尾迹为空或表面节点数不同")
    wake = np.array([line.split() for line in lines[start+1:start+1+count]], dtype=float)
    groups = {}
    for index, point in enumerate(wake):
        groups.setdefault(tuple(point[1:]), []).append(index)
    tree, moved, max_shift = cKDTree(source), wake.copy(), 0.0
    for indices in groups.values():
        anchor = min(indices, key=lambda i: wake[i, 0])
        distance, node = tree.query(wake[anchor], k=2)
        if distance[0] > 2e-6 or distance[1]-distance[0] < 1e-8:
            raise ValueError("参考尾迹锚点未唯一匹配表面节点")
        vertex = int(node[0])
        max_shift = max(max_shift, float(np.linalg.norm(target[vertex]-source[vertex])))
        moved[indices] = target[vertex]+wake[indices]-wake[anchor]
        if not np.allclose(moved[anchor], target[vertex], rtol=0, atol=1e-12):
            raise ValueError("目标尾迹锚点未贴合表面")
    lines[start+1:start+1+count] = [" ".join(f"{x:.12e}" for x in point) for point in moved]
    return "\n".join(lines)+"\n", max_shift


def replace_axis(text, label, values):
    lines = text.splitlines()
    begin = next(i for i, line in enumerate(lines) if line.strip() == label)+1
    count, end, found = int(lines[begin]), begin+1, 0
    while found < count:
        found += len(lines[end].split())
        end += 1
    if found != count:
        raise ValueError(f"原主控工况长度无效：{label}")
    lines[begin:end] = [str(len(values)), " ".join(f"{v:.16g}" for v in values)]
    return "\n".join(lines)+"\n"


def prepare(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_book = root/"LowAR_baseline.xlsx"
    output = DATA_DIR/"MA37B_Base_AeroCoefficients.xlsx"
    if not source_book.exists():
        write_content(source_book, output.read_bytes())
    sheets = read_sheets(source_book)
    if dict((r["项目"], r["说明"]) for r in table(sheets, "数据说明")).get("标识") != model.BASE_IDENTIFIER:
        raise ValueError("Low AR来源不是本基准气动工作簿")
    config = base.load_config(DATA_DIR/"MA37B_DOE_Base")
    shapes = base.verified_shapes(config)
    originals, cases = base.checked_conditions(config, shapes)
    lowar = table(sheets, "零舵偏查表")
    by_id = {int(r["序号"]): r for r in lowar}
    if len(by_id) != len(lowar) or len(lowar) != len(originals):
        raise ValueError("Low AR来源覆盖不完整或序号重复")
    for row in originals:
        previous = by_id[int(row["序号"])]
        for column in base.headers_for(config["columns"]):
            equal = (model.reference_point(row[column]) == model.reference_point(previous[column])) if column == "CG" else base.same_value(row[column], previous[column])
            if not equal:
                raise ValueError(f"Low AR来源工况与当前输入不一致：{row['序号']}/{column}")
    template = batch.load_template(REFERENCE)
    text = template["data"][".stp"].decode("ascii")
    if "LowSpeedMethod: 1" not in text:
        raise ValueError("参考设置未采用Fast Panel")
    source_mesh = mesh_points(REFERENCE.with_suffix(".msh"))
    points = []
    for shape in shapes:
        group = [c for c in cases[shape["name"]] if c["mach"] == .6]
        alpha, note = calculate_alpha_trim(group, {int(c["case_id"]): (by_id[int(c["case_id"])]["CL"],) for c in group}, config["mass_kg"])
        if alpha is None or any(not base.same_value(by_id[int(c["case_id"])]["alpha_trim"], alpha) for c in group):
            raise ValueError(f"Low AR参考攻角不能复现：{shape['id']}；{note}")
        for coefficient in ("CFy", "CMx", "CMz"):
            for attack in {c["alpha_deg"] for c in group}:
                if len({by_id[int(c["case_id"])][coefficient] for c in group if c["alpha_deg"] == attack}) != 1:
                    raise ValueError("来源Ma0.6并非原有Low AR无侧滑响应数据")
        folder = root/shape["name"]
        folder.mkdir(exist_ok=True)
        path = folder/(shape["name"]+"_H10km_Ma0p6_beta.cbaero")
        original = shape["folder"]/"CBAERO/H10km_Ma0p6"/(shape["name"]+"_H10km_Ma0p6.cbaero")
        control = replace_axis(original.read_text(encoding="ascii"), "Angle of Attack", [alpha])
        control = replace_axis(control, "Angle of SideSlip", [0.0, BETA_DEG])
        write_content(path, control.encode("ascii"))
        write_content(path.with_suffix(".msh"), shape["msh"].read_bytes())
        if batch.mesh_signature(path.with_suffix(".msh")) != template["signature"]:
            raise ValueError("参考尾迹与目标外形拓扑不一致")
        own_text, movement = mapped_wakes(text, source_mesh, mesh_points(path.with_suffix(".msh")))
        own_template = dict(template, data=dict(template["data"], **{".stp": own_text.encode("ascii")}))
        refs, axes = batch.read_control(path)
        project = dict(input=path, mesh=path.with_suffix(".msh"), references=refs, axes=axes)
        batch.prepare_text(project, own_template)
        points.append(dict(id=shape["id"], project=path.relative_to(root).as_posix(), alpha_deg=alpha,
            beta_deg=[0.0, BETA_DEG], q_bar=group[0]["q_bar"], wake_anchor_max_movement_m=movement))
    workflow = dict(stage=STAGE, root=str(root), source_book=str(source_book), output=str(output),
        base_root=config["root"], reference_setup=str(REFERENCE), mass_kg=config["mass_kg"],
        cg_basic_m=config["cg_basic_m"], beta_step_deg=BETA_DEG, points=points)
    write_content(root/"workflow_config.json", base.json_bytes(workflow))
    record_stage(root, "LowAR与FastPanel侧滑组合", [f"状态：PREPARED_NOT_RUN；61构型/122工况；采用父级：{root}",
        f"来源：{source_book} -> Low AR参考攻角及保留的纵向/舵效数据；{REFERENCE} -> 用户Fast Panel尾迹拓扑",
        "各构型仅alpha_ref、beta=0/+5deg；尾迹按同拓扑表面节点移动锚点，保持+X条带和原插值权重；原网格不修改",
        "参考攻角为既有统一质量下的1g升力平衡，未联立俯仰力矩；方法/容差沿用参考设置，未进行独立工程精度验证",
        "编号子目录为独立原生算例；results_analysis为完成状态与侧滑结果；本次其它Mach、Delta、Fluent及结构任务未求解"])
    return workflow


def projects_and_records(root):
    root = Path(root).resolve()
    previous = root/"results_analysis/analysis_summary.json"
    saved = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else {}
    previous_records = {r["project"]: r for r in saved.get("projects", [])}
    workflow = json.loads((root/"workflow_config.json").read_text(encoding="utf-8"))
    if workflow.get("stage") != STAGE or Path(workflow["root"]).resolve() != root:
        raise ValueError("原生任务配置不属于本组合流程或根目录不匹配")
    projects, records = [], []
    for point in workflow["points"]:
        path = (root/point["project"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("原生项目路径超出本任务目录")
        refs, axes = batch.read_control(path)
        project = dict(input=path, mesh=path.with_suffix(".msh"), references=refs, axes=axes)
        record = dict(project=point["project"], id=point["id"], state="PREPARED", case_count=2,
            mach=axes[0][0], q_bar=axes[1][0], alpha_deg=list(axes[2]), beta_deg=list(axes[3]),
            references={k: refs[k] for k in ("Sref", "Cref", "Bref", "X_cg", "Y_cg", "Z_cg", "scale")},
            solver_mode="direct", solver_log=str(path.with_suffix(".solver.log").relative_to(root)))
        if point["project"] in previous_records:
            record = previous_records[point["project"]]
            if record["state"] == "OUTPUT_CHECKS_PASSED":
                batch.verify_reusable_result(project, record)
        projects.append(project)
        records.append(record)
    return projects, records


def save_state(root, records, state, error=None):
    value = dict(stage=batch.STAGE, workflow=STAGE, state=state, projects=records,
        method="Fast Panel Code", reference_state="Low AR beta0 L=mg", beta_step_deg=BETA_DEG,
        negative_beta="NOT_RUN_USER_SYMMETRY_ASSUMPTION", error=error)
    batch.atomic_write(Path(root)/"results_analysis/analysis_summary.json", base.json_bytes(value))


def native_values(project):
    """核对两套原生面元场完整性，并读取同一攻角的beta0/+5总量。"""
    path, axes = project["input"], project["axes"]
    text = path.with_suffix(".solver.log").read_text(encoding="utf-8", errors="replace")
    if text.count("FastPanel Solve for base vehicle") != 2 or "Low AR Solve" in text:
        raise ValueError("原生日志没有完整的两次Fast Panel求解")
    data = path.with_suffix(".adb").read_bytes()
    header = struct.unpack_from("<7i", data)
    nodes, triangles = batch.mesh_signature(project["mesh"])[:2]
    if header != (-123789452, nodes, triangles, 1, 1, 1, 2):
        raise ValueError("ADB头部的网格或工况数不匹配")
    geometry_end = 4*(7+6+sum(map(len, axes))+1+7*triangles+3*nodes+3)
    frame_size = 4*(3+17*triangles)
    if len(data) != geometry_end+2*frame_size:
        raise ValueError("ADB长度不完整")
    for index in range(2):
        pressure = np.frombuffer(data, dtype="<f4", count=17*triangles,
            offset=geometry_end+index*frame_size+12).reshape(triangles, 17)[:, 1]
        if not np.all(np.isfinite(pressure)):
            raise ValueError("ADB表面压力存在非有限值")
    tables = batch.read_results(project)
    keys = list(product(*axes))
    _, side, issues = batch.dat_reader()(path.with_suffix(".CSw.Totl.dat"))
    if issues or len(side) != 2:
        raise ValueError("CSw总量缺失或格式错误")
    tables["CSw", "Totl"] = {match_key(k, keys): value for k, value in side.items()}
    return [{c: tables[{"CL": "CLw", "CD": "CDw", "CS": "CSw"}.get(c, c), "Totl"][key]
             for c in COEFFICIENTS} for key in keys]


def solve_one(root, project, record):
    if record["state"] == "OUTPUT_CHECKS_PASSED":
        batch.verify_reusable_result(project, record)
        native_values(project)
        return
    executable = batch.program("cbaero")
    record["state"] = "SOLVING"
    print(f"[求解] 外形{record['id']}；alpha={record['alpha_deg'][0]:.10f}deg；beta=0/+5deg", flush=True)
    try:
        record["elapsed_seconds"] = batch.run_solver(project, executable, batch.child_environment(executable), mode="direct")
        native_values(project)
        record.update(state="OUTPUT_CHECKS_PASSED", native_exit_code=0)
    except Exception as error:
        record.update(state="FAILED", error=str(error))
        raise


def run_all(root):
    projects, records = projects_and_records(root)
    save_state(root, records, "RUNNING")
    try:
        solve_one(root, projects[0], records[0])
        save_state(root, records, "RUNNING")
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(solve_one, root, p, r): r for p, r in zip(projects[1:], records[1:])}
            for future in as_completed(futures):
                future.result()
                save_state(root, records, "RUNNING")
                print(f"[完成项目] {sum(r['state']=='OUTPUT_CHECKS_PASSED' for r in records)}/{len(records)}", flush=True)
    except Exception as error:
        save_state(root, records, "FAILED", str(error))
        raise
    save_state(root, records, "OUTPUT_CHECKS_PASSED")
    return records


def wind_from_frd(force, alpha, beta):
    x, y, z = force
    ca, sa, cb, sb = math.cos(alpha), math.sin(alpha), math.cos(beta), math.sin(beta)
    return [x*sa-z*ca, -x*ca*cb-y*sb-z*sa*cb, -x*ca*sb+y*cb-z*sa*sb]


def combined_beta(c0, fp0, fp5, alpha):
    """保留Low AR纵向分量，仅叠加FP的CY/Cl/Cn侧滑增量；角度输入为deg。"""
    f0, f5 = model.native_frd(fp0), model.native_frd(fp5)
    mixed = list(c0)
    for destination, source in ((4, 1), (6, 3), (8, 5)):
        mixed[destination] += f5[source]-f0[source]
    mixed[:3] = wind_from_frd(mixed[3:6], math.radians(alpha), math.radians(BETA_DEG))
    mixed[0] = c0[0]
    return [(a-b)/math.radians(BETA_DEG) for a, b in zip(mixed, c0)], mixed


def update_sheets(sheets, derivatives, workflow):
    quality = "Low AR基准+Fast Panel侧滑增量；β=0→5deg单侧差分；对称延拓；工程精度待验证"
    for sheet in sheets:
        index = {name: i for i, name in enumerate(sheet["headers"])}
        if sheet["name"] not in ("模型系数", "参考点系数", "静态导数"):
            continue
        for row in sheet["rows"]:
            if row[index["Ma"]] != .6:
                continue
            derivative = derivatives[int(row[index["外形序号"]])]
            if sheet["name"] == "模型系数":
                for name in ("CY", "Cl", "Cn"):
                    row[index[name+"_beta"]] = derivative[model.MODEL_COEFFICIENTS.index(name)]
                row[index["适用状态"]] = "混合局部近似"
                row[index["质量提示"]] = quality+"；负CD保留"
            elif sheet["name"] == "参考点系数":
                row[index["质量提示"]] = quality+"；本页β0保持Low AR；负CD保留"
            else:
                row[index["dC_dbeta_right (1/rad)"]] = derivative[model.MODEL_COEFFICIENTS.index(row[index["系数"]])]
                row[index["beta_step (deg)"]] = BETA_DEG
                row[index["方法说明"]] = "α项Low AR；β项同α_ref的FP 0→5deg；CY/Cl/Cn叠加增量，风轴由机体系换算；负β对称延拓"
    changes = {
        "数据状态": "STATIC_CONTROL_ONLY；Ma0.6采用Low AR基准与Fast Panel侧滑增量；已完成原生输出检查，未完成独立工程精度验证",
        "来源零舵偏": str(Path(workflow["source_book"]))+" / 零舵偏查表（Ma0.6 Low AR历史数据；其它Ma沿用原方法）",
        "来源舵偏": str(Path(workflow["source_book"]))+" / 舵偏查表（既有结果，本轮未重算）",
        "侧滑斜率": "Ma0.6：在Low AR参考攻角取FP的β0/+5deg差分：CY_beta=ΔCFy/rad(5)，Cl_beta=-ΔCMx/rad(5)，Cn_beta=-ΔCMz/rad(5)；其它Ma保持0→2deg。\n原值与差分：MA37B_Base_FastPanel_Beta_Ma0p6/results_analysis/beta_derivatives.csv",
        "侧滑无响应": "原Low AR的Ma0.6侧滑无响应仍保留在零舵偏查表作为来源证据；模型页的三个beta参数现由Fast Panel补充。原始查表页未被改成全攻角混合数据库",
        "横侧向公式": "CY=CY_beta*beta+CY_delta_a*delta_a；Cl/Cn同式；beta/舵偏均rad。Ma0.6的beta项来自Fast Panel同参考攻角增量，其余参数保持Low AR；零输入偏置留在参考点页",
        "质量提示": "Low AR负CD保留。FP沿用参考6条尾迹边/360节点/348三角形并映射锚点。\nTrefftz远场CL/CD为NaN（参考算例也有），未使用；表面积分六分量和压力有限。\n未验证负β、步长、网格或Fluent精度。",
        "适用范围": "定常刚性气动和参考攻角附近的差分研究；Ma0.6侧滑采用0→5deg割线，负beta按用户左右对称假设延拓；不据此认定大侧滑、全攻角耦合、压力载荷或闭环性能已验证",
    }
    notes = next(s for s in sheets if s["name"] == "数据说明")
    for row in notes["rows"]:
        if row[0] in changes:
            row[1] = changes[row[0]]


def preserve_filters(source, output):
    """Artifact Tool生成数据；普通工作表筛选由来源OOXML原样保留。"""
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    relation = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    def sheet_paths(archive):
        links = {r.attrib["Id"]: r.attrib["Target"]
                 for r in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        result = {}
        for sheet in ET.fromstring(archive.read("xl/workbook.xml")).find(namespace+"sheets"):
            target = links[sheet.attrib[relation]]
            result[sheet.attrib["name"]] = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
        return result
    output = Path(output)
    original, changes = output.read_bytes(), {}
    with ZipFile(source) as old, ZipFile(output) as new:
        previous, current = sheet_paths(old), sheet_paths(new)
        for name, path in previous.items():
            control = ET.fromstring(old.read(path)).find(namespace+"autoFilter")
            if control is None:
                continue
            content = new.read(current[name])
            if ET.fromstring(content).find(namespace+"autoFilter") is not None:
                continue
            location = re.search(rb"</(?:[A-Za-z_][\w.-]*:)?sheetData\s*>", content)
            if location is None:
                raise ValueError("导出工作表缺少sheetData，无法保留原筛选")
            fragment = ET.tostring(control, encoding="utf-8")
            changes[current[name]] = content[:location.end()]+fragment+content[location.end():]
        if not changes:
            return
        with TemporaryDirectory(dir=output.parent, prefix=".ma37b_filters_") as directory:
            prepared = Path(directory)/output.name
            with ZipFile(prepared, "w") as archive:
                for item in new.infolist():
                    archive.writestr(item, changes.get(item.filename, new.read(item.filename)))
            if output.read_bytes() != original:
                raise RuntimeError("保留筛选期间目标文件发生变化，未覆盖")
            # 关闭读取句柄后再替换，兼容Windows文件共享规则。
            new.close()
            prepared.replace(output)
    print("[保留格式] 原工作表筛选配置已保留", flush=True)


def extract(root):
    root = Path(root).resolve()
    workflow = json.loads((root/"workflow_config.json").read_text(encoding="utf-8"))
    if workflow["stage"] != STAGE or Path(workflow["root"]).resolve() != root:
        raise ValueError("组合任务的来源或根目录不匹配")
    source, output = Path(workflow["source_book"]), Path(workflow["output"])
    sheets = read_sheets(source)
    references = {int(r["外形序号"]): r for r in table(sheets, "参考点系数") if r["Ma"] == .6}
    projects, records = projects_and_records(root)
    if len(projects) != 61 or len(references) != 61 or any(r["state"] != "OUTPUT_CHECKS_PASSED" for r in records):
        raise ValueError("61个构型的两侧滑工况尚未全部通过检查，未更新工作簿")
    derivatives, samples = {}, []
    for project, record in zip(projects, records):
        batch.verify_reusable_result(project, record)
        fp0, fp5 = native_values(project)
        diagnostic = " ".join(project["input"].with_suffix("."+name+".dat").read_text(encoding="ascii")
            for name in ("CLtrefftz", "CDtrefftz"))
        record["trefftz_status"] = "NONFINITE_NOT_USED" if re.search(r"\bnan\b", diagnostic, re.I) else "FINITE_NOT_USED"
        record["requested_coefficients_status"] = "FINITE_COMPLETE"
        record["adb_pressure_status"] = "FINITE_COMPLETE"
        ref, settings = references[record["id"]], project["references"]
        if not base.same_value(ref["alpha_trim (deg)"], record["alpha_deg"][0]):
            raise ValueError("Fast Panel工况不在Low AR参考攻角")
        for name, field in (("Sref", "Sref (m2)"), ("Cref", "Cref (m)"), ("Bref", "Bref (m)"),
                            ("X_cg", "Xref_A (m)"), ("Y_cg", "Yref_A (m)"), ("Z_cg", "Zref_A (m)")):
            if not math.isclose(settings[name], ref[field], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"Fast Panel与Low AR参考量不同：{record['id']}/{name}")
        c0 = [ref[c] for c in model.MODEL_COEFFICIENTS]
        slopes, _ = combined_beta(c0, fp0, fp5, ref["alpha_trim (deg)"])
        if not all(math.isfinite(x) for x in slopes):
            raise ValueError("侧滑差分出现非有限值")
        derivatives[record["id"]] = slopes
        samples.append([record["id"], ref["alpha_trim (deg)"], BETA_DEG,
            *[v[c] for c in ("CFy", "CMx", "CMz") for v in (fp0, fp5)],
            *[slopes[model.MODEL_COEFFICIENTS.index(c)] for c in ("CY", "Cl", "Cn")], record["project"]])
    update_sheets(sheets, derivatives, workflow)
    if not book_matches(output, sheets):
        original = output.read_bytes()
        if original != source.read_bytes():
            raise FileExistsError("当前目标表与保留的Low AR来源不同且不是预期组合结果，未覆盖")
        with TemporaryDirectory(dir=output.parent, prefix=".ma37b_hybrid_") as directory:
            prepared = Path(directory)/output.name
            write_book(prepared, sheets, (source,), template=source)
            preserve_filters(source, prepared)
            if output.read_bytes() != original:
                raise RuntimeError("导出期间目标工作簿发生变化，未覆盖")
            prepared.replace(output)
    else:
        preserve_filters(source, output)
        print(f"[复用] 组合工作簿内容一致：{output}", flush=True)
    report = root/"results_analysis"
    report.mkdir(exist_ok=True)
    with (report/"beta_derivatives.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["shape_id", "alpha_ref_deg", "beta_step_deg", "CFy_beta0", "CFy_beta5", "CMx_beta0", "CMx_beta5", "CMz_beta0", "CMz_beta5", "CY_beta_per_rad", "Cl_beta_per_rad", "Cn_beta_per_rad", "native_project"])
        writer.writerows(samples)
    zero, delta = table(sheets, "零舵偏查表"), table(sheets, "舵偏查表")
    summary = dict(stage=model.BASE_IDENTIFIER, state="DATA_GENERATED_WITH_LIMITATIONS", output=str(output),
        shapes=61, reference_points=305, zero_rows=len(zero), delta_rows=len(delta), static_derivative_rows=2745,
        control_derivative_rows=2745, model_parameter_columns=15, mass_kg=workflow["mass_kg"],
        cg_basic_m=workflow["cg_basic_m"], lateral_no_beta_response_points=0, blank_model_beta_derivatives=0,
        ma0p6_hybrid_points=61, beta_step_ma0p6_deg=BETA_DEG, fast_panel_native_conditions=122,
        zero_source=str(source), delta_source=str(source), fast_panel_root=str(root),
        negative_cd_zero_rows=sum(r["CD"] < 0 for r in zero), negative_cd_delta_rows=sum(r["CD"] < 0 for r in delta),
        max_lift_balance_error_N=max(abs(r["lift_balance_error (N)"]) for r in table(sheets, "参考点系数")),
        moment_reference="specified_BASIC_CG", angular_derivative_unit="1/rad", method="Low AR baseline + Fast Panel beta increments",
        alpha_ref_range_deg=[min(r[1] for r in samples), max(r[1] for r in samples)],
        beta_derivative_ranges={c: [min(r[9+i] for r in samples), max(r[9+i] for r in samples)] for i, c in enumerate(("CY", "Cl", "Cn"))},
        trefftz_nonfinite_projects=sum(r["trefftz_status"] == "NONFINITE_NOT_USED" for r in records),
        limitations=["1g lift balance only, not full moment trim", "positive beta 0/5 only; negative beta uses user symmetry assumption", "user reference wake topology retained and mapped; no independent physical validation", "Low AR negative drag retained", "Trefftz far-field CL/CD nonfinite and not used; surface-integrated requested coefficients are finite"])
    batch.atomic_write(DATA_DIR/"results_analysis/ma37b_base_aero_summary.json", base.json_bytes(summary))
    native = json.loads((report/"analysis_summary.json").read_text(encoding="utf-8"))
    native["projects"] = records
    native["scope"] = "正常退出、所需24类系数和ADB表面压力检查通过；Trefftz远场CL/CD非有限且未使用；不代表独立工程精度验证"
    native["postprocessing"] = dict(state="EXTRACTED_WITH_LIMITATIONS", output=str(output), model_beta_parameters_updated=183,
        source_book=str(source), beta_derivatives=str(report/"beta_derivatives.csv"))
    batch.atomic_write(report/"analysis_summary.json", base.json_bytes(native))
    description = "LowAR_baseline.xlsx：本轮实际输入，保留原气动数据库及Ma0.6 Low AR曲线/舵效；其它Ma原方法不变。\n编号子目录：各构型alpha_ref、beta=0/+5deg的原生MSH/STP/CBAERO、solver.log、ADB及系数表。\nresults_analysis/analysis_summary.json：61项目/122工况的原生状态、时间、工况、参考量及后处理状态。\nresults_analysis/beta_derivatives.csv：61行参考攻角、beta步长、三个原生系数在0/+5deg的值及FRD的CY/Cl/Cn每rad差分，最后一列为原生项目相对路径。\n最终工作簿在父级MA37B_Base_AeroCoefficients.xlsx；保留原七表结构，Ma0.6模型/静态侧滑项更新，纵向、舵效、其它Ma和原始查表页保持来源值。\n"
    description += "Trefftz远场CL/CD在各工况为NaN，沿用的用户参考算例也有此现象；本次未使用，只采用完整有限的表面积分六分量。\n"
    batch.atomic_write(report/"文件说明.txt", description.encode("utf-8"))
    base.record_stage(root, "LowAR与FastPanel侧滑组合", [f"最终采用：{root}；状态：EXTRACTED_WITH_LIMITATIONS；61项目/122工况正常完成，183个模型beta参数已更新",
        f"来源：{source} -> Low AR参考状态、纵向和既有舵效；{workflow['reference_setup']} -> Fast Panel尾迹拓扑及锚点映射",
        f"输出：{output}；差分：{report/'beta_derivatives.csv'}；原生状态：{report/'analysis_summary.json'}",
        "beta仅0/+5deg，负侧滑按用户对称假设延拓；参考攻角为1g升力平衡，未联立俯仰力矩；容差沿用原设置，未做网格/步长/Fluent或独立工程精度验证",
        "编号子目录为本轮独立原生算例；LowAR_baseline.xlsx为必要来源输入；results_analysis为状态和差分；其它Mach/舵偏/结构未重新求解"])
    parent_note = DATA_DIR/"任务说明.txt"
    marker = "Ma0.6 LowAR基准与FastPanel侧滑"
    block = "\n".join([f"【{marker}】", f"最终采用：{root}；状态：DATA_GENERATED_WITH_LIMITATIONS；输出：{output}",
        "Low AR参考攻角+纵向/舵效；Fast Panel同攻角beta0/+5deg补充CY_beta/Cl_beta/Cn_beta；61原生项目/122工况通过输出检查，负侧滑未求解",
        f"来源及用途：{source} -> 既有基准；本任务编号目录 -> 新侧滑增量；状态与差分位于{report}",
        "原七工作表保留；其它Ma、原始查表、纵向及舵效数值保持来源；1g平衡不等同完整配平；负CD及方法工程精度限制保留；本次未运行其它求解任务", f"【{marker}结束】", ""])
    previous = parent_note.read_text(encoding="utf-8") if parent_note.exists() else ""
    previous = re.sub(r"【"+re.escape(marker)+r"】.*?【"+re.escape(marker)+r"结束】\s*", "", previous, flags=re.S)
    batch.atomic_write(parent_note, (block+"\n"+previous).encode("utf-8"))
    parent_desc = DATA_DIR/"results_analysis/文件说明.txt"
    lines = parent_desc.read_text(encoding="utf-8").splitlines() if parent_desc.exists() else []
    lines = [line for line in lines if not line.startswith(("本次基准重提取：", "Ma0.6组合更新："))]
    lines.insert(0, "Ma0.6组合更新：ma37b_base_aero_summary.json记录Low AR基准+Fast Panel侧滑增量已提取，183个beta参数已更新；原生状态/CSV和Low AR来源保存在MA37B_Base_FastPanel_Beta_Ma0p6。")
    batch.atomic_write(parent_desc, ("\n".join(lines)+"\n").encode("utf-8"))
    print(f"[完成] 305个参考点；Ma0.6的61组/183个beta参数已补充：{output}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run", action="store_true", help="准备输入、先导验收、最多8个独立原生进程并行求解，再提取")
    actions.add_argument("--prepare-only", action="store_true", help="仅准备本轮输入；不启动求解器或更新最终工作簿")
    args = parser.parse_args(argv)
    try:
        if args.prepare_only or (args.run and not (args.root/"workflow_config.json").is_file()):
            prepare(args.root)
        if args.prepare_only:
            return 0
        if args.run:
            run_all(args.root)
        extract(args.root)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(f"[错误] Low AR/Fast Panel组合流程停止：{error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
