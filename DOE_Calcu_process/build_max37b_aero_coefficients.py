#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""组合零舵偏与舵偏数据，生成刚性六自由度模型的定常气动/舵效数据表。"""
import argparse
import ast
import filecmp
from itertools import product
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from extract_cbaero_coefficients import COEFFICIENTS, EXTRA_HEADERS, GRAVITY_M_S2, SUCCESS
from extract_max37b_delta_coefficients import same_value, write_book, book_matches, preparation_settings
from max37b_common import (DATA_DIR, DEFAULT_DOE, DEFAULT_ROOT, MORPH_COLUMNS, OUTPUT_HEADERS,
    integer, number, parameter_key, read_shapes, read_table, record_stage, reject_input_overwrite)
from prepare_max37b_delta import DEFAULT_COEFFICIENTS, DEFAULT_DELTA, VARIANTS, read_trim_points

FRD = ("CX", "CY", "CZ", "Cl", "Cm", "Cn")
MODEL_COEFFICIENTS = ("CL", "CD", "CS", *FRD)
IDENTIFIER = "MAX37B_RIGID_STATIC_CONTROL_AERO_V2"
BASE_IDENTIFIER = "MA37B_BASE_RIGID_STATIC_CONTROL_AERO_V1"
PARAMETERS = ("CX0", "CX_alpha", "CX_delta_e", "CZ0", "CZ_alpha", "CZ_delta_e",
              "Cm0", "Cm_alpha", "Cm_delta_e", "CY_beta", "CY_delta_a",
              "Cl_beta", "Cl_delta_a", "Cn_beta", "Cn_delta_a")


def wind_to_frd(wind, alpha, beta):
    """风轴CL/CD/CS -> 前/右/下机体力系数；角度为rad。"""
    lift, drag, side = wind
    ca, sa, cb, sb = math.cos(alpha), math.sin(alpha), math.cos(beta), math.sin(beta)
    return (lift*sa-drag*ca*cb-side*ca*sb, -drag*sb+side*cb,
            -lift*ca-drag*sa*cb-side*sa*sb)


def native_frd(row):
    return [-row["CFx"], row["CFy"], -row["CFz"], -row["CMx"], row["CMy"], -row["CMz"]]


def reference_point(value):
    try:
        coordinates = ast.literal_eval(str(value))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"力矩参考点不是有效三元组：{value!r}") from exc
    if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 3:
        raise ValueError(f"力矩参考点必须为三个BASIC坐标：{value!r}")
    return tuple(number(x, "力矩参考点m") for x in coordinates)


def shift_coefficients(values, source_ref, target_ref, bref, cref):
    """九系数/九项导数的线性参考点迁移；值的顺序为CL/CD/CS、FRD六分量。"""
    dx, dy, dz = (sign*(a-b) for sign, a, b in zip((-1, 1, -1), source_ref, target_ref))
    fx, fy, fz = values[3:6]
    correction = (dy*fz-dz*fy, dz*fx-dx*fz, dx*fy-dy*fx)
    result = list(values)
    for index, change, length in zip((6, 7, 8), correction, (bref, cref, bref)):
        result[index] += change/length
    return result


def checked_rows(path, conditions, shapes, parameter_columns=MORPH_COLUMNS, condition_headers=OUTPUT_HEADERS):
    headers, rows = read_table(path, (*condition_headers, *EXTRA_HEADERS))
    if headers != (*condition_headers, *EXTRA_HEADERS):
        raise ValueError(f"提取表必须为当前工况字段加14列提取信息：{path}")
    _, source = read_table(conditions, condition_headers)
    originals = {integer(r["序号"], "源序号", allow_zero=True): r for r in source}
    if len(originals) != len(source):
        raise ValueError(f"源工况序号重复：{conditions}")
    lookup = {s["key"]: s for s in shapes}
    seen, residual = set(), 0.0
    for row in rows:
        serial = integer(row["序号"], "序号", allow_zero=True)
        if serial in seen or serial not in originals or row["提取状态"] != SUCCESS:
            raise ValueError(f"提取表序号重复、未匹配或未完整：{path}/{serial}")
        seen.add(serial)
        for column in condition_headers:
            valid = all(same_value(a, b) for a, b in zip(reference_point(row[column]), reference_point(originals[serial][column]))) if column == "CG" else same_value(row[column], originals[serial][column])
            if not valid:
                raise ValueError(f"提取表与工况表不一致：{path}/{serial}/{column}")
        key = parameter_key(row[c] for c in parameter_columns)
        if key not in lookup or integer(row["外形序号"], "外形序号", allow_zero=True) != lookup[key]["id"]:
            raise ValueError(f"提取数据未唯一匹配原DOE外形：{path}/{serial}")
        for c in (*COEFFICIENTS, "alpha_trim"):
            row[c] = number(row[c], c)
        predicted = wind_to_frd([row[c] for c in ("CL", "CD", "CS")],
                                math.radians(row["Alpha (deg)"]), math.radians(row["Beta (deg)"]))
        for actual, expected in zip(native_frd(row)[:3], predicted):
            residual = max(residual, abs(actual-expected))
            if not math.isclose(actual, expected, rel_tol=2e-6, abs_tol=1e-6):
                raise ValueError(f"原生风轴与机体力转换不一致：{path}/{serial}")
    if seen != set(originals):
        raise ValueError(f"提取表未覆盖工况总表：{path}")
    return rows, residual


def curve_at(curve, target, beta):
    """先线性插值风轴系数/力矩，再在查询角度旋转力；返回每rad攻角斜率。"""
    curve = sorted(curve, key=lambda r: r["Alpha (deg)"])
    alphas = [r["Alpha (deg)"] for r in curve]
    if len(alphas) < 2 or len(set(alphas)) != len(alphas) or target < alphas[0] or target > alphas[-1]:
        raise ValueError(f"攻角未被唯一曲线包住，不外推：{target}/{alphas}")
    index = next((i for i in range(len(alphas)-1) if alphas[i] <= target < alphas[i+1]), len(alphas)-2)
    left, right = curve[index:index+2]
    low, high = alphas[index:index+2]
    fraction, h = (target-low)/(high-low), math.radians(high-low)
    fields = ("CL", "CD", "CS", "CMx", "CMy", "CMz")
    raw = [left[c]+fraction*(right[c]-left[c]) for c in fields]
    slope = [(right[c]-left[c])/h for c in fields]
    alpha, beta = math.radians(target), math.radians(beta)
    ca, sa, cb, sb = math.cos(alpha), math.sin(alpha), math.cos(beta), math.sin(beta)
    lift, drag, side = raw[:3]
    dl, dd, ds = slope[:3]
    force_slope = [dl*sa+lift*ca-dd*ca*cb+drag*sa*cb-ds*ca*sb+side*sa*sb,
                   -dd*sb+ds*cb,
                   -dl*ca+lift*sa-dd*sa*cb-drag*ca*cb-ds*sa*sb-side*ca*sb]
    values = [*raw[:3], *wind_to_frd(raw[:3], alpha, beta), -raw[3], raw[4], -raw[5]]
    derivatives = [*slope[:3], *force_slope, -slope[3], slope[4], -slope[5]]
    return values, derivatives, (low, high)


def control_at(row):
    wind = [row[c] for c in ("CL", "CD", "CS")]
    return [*wind, *wind_to_frd(wind, math.radians(row["Alpha (deg)"]), math.radians(row["Beta (deg)"])),
            -row["CMx"], row["CMy"], -row["CMz"]]


def make_sheets(zero_rows, delta_rows, shapes, points, zero_source, delta_source,
                parameter_columns=MORPH_COLUMNS, condition_headers=OUTPUT_HEADERS,
                identifier=IDENTIFIER, settings_source="舵偏批次delta_preparation.json"):
    groups, controls = {}, {}
    for row in zero_rows:
        if row["Delta_e (deg)"] != 0 or row["Delta_a (deg)"] != 0:
            raise ValueError("零舵偏数据出现非零舵偏")
        key = (row["外形序号"], row["H (km)"], row["Ma"])
        groups.setdefault(key, []).append(row)
    for row in delta_rows:
        key = (row["外形序号"], row["H (km)"], row["Ma"])
        control = (row["Delta_e (deg)"], row["Delta_a (deg)"])
        if control in controls.setdefault(key, {}):
            raise ValueError(f"重复舵偏工况：{key}/{control}")
        controls[key][control] = row
    expected_groups = {(s["id"], p["height_km"], p["mach"]) for s in shapes for p in points[s["name"]]}
    if set(groups) != expected_groups or set(controls) != expected_groups:
        raise ValueError("零舵偏/舵偏数据的外形×高度/Ma覆盖不一致")
    point_lookup = {(s["id"], p["height_km"], p["mach"]): p for s in shapes for p in points[s["name"]]}
    first_point = next(iter(point_lookup.values()))
    per_shape = "Mass (kg)" in condition_headers
    mass_kg = number(first_point["mass_kg"], "批次质量kg", positive=True)
    target_ref = tuple(first_point["cg_m"])
    refs, static, effects, model_rows = [], [], [], []
    no_beta_response_count = 0
    max_lift_error = 0.0
    hde, hda = math.radians(15), math.radians(10)
    shape_lookup = {s["id"]: s for s in shapes}
    for key, rows in sorted(groups.items()):
        sid, height, mach = key
        shape, first = shape_lookup[sid], rows[0]
        point = point_lookup[key]
        trim = point["alpha_deg"]
        if per_shape:
            mass_kg = number(point["mass_kg"], "构型质量kg", positive=True)
            target_ref = tuple(point["cg_m"])
        load_factor = number(point.get("load_factor", 1.0), "n_z", positive=True)
        if point["mass_kg"] != mass_kg or tuple(point["cg_m"]) != target_ref:
            raise ValueError("同批次质量或目标质心不一致")
        alphas, betas = sorted({r["Alpha (deg)"] for r in rows}), sorted({r["Beta (deg)"] for r in rows})
        if len(rows) != len(alphas)*len(betas) or {(r["Alpha (deg)"], r["Beta (deg)"]) for r in rows} != set(product(alphas, betas)):
            raise ValueError(f"零舵偏攻角/侧滑角组合缺失或重复：{key}")
        if betas != [0, 2, 5]:
            raise ValueError(f"当前单侧侧滑差分口径要求beta=0/2/5deg：{key}/{betas}")
        if set(controls[key]) != {(de, da) for _, de, da in VARIANTS}:
            raise ValueError(f"舵偏工况必须为(-15,0)/(15,0)/(0,10)：{key}")
        for r in (*rows, *controls[key].values()):
            for column in (*parameter_columns, "Sref (m2)", "Cref (m)", "Bref (m)", "H (km)", "rho (kg/m3)", "a (m/s)", "Ma", "Dynamic Pressure (kPa)", *(("Mass (kg)", "n_z") if per_shape else ())):
                if not same_value(r[column], first[column]):
                    raise ValueError(f"同组工况/参考量不一致：{key}/{column}")
        source_ref = reference_point(first["CG"])
        if any(reference_point(r["CG"]) != source_ref for r in rows):
            raise ValueError(f"同组零舵偏力矩参考点不一致：{key}")
        for r in controls[key].values():
            if not same_value(r["Alpha (deg)"], trim) or not same_value(r["alpha_trim"], trim) or r["Beta (deg)"] != 0:
                raise ValueError(f"舵偏数据未位于源alpha_trim/beta0：{key}")
            if any(not same_value(a, b) for a, b in zip(reference_point(r["CG"]), target_ref)):
                raise ValueError(f"舵偏力矩参考点与本批次BASIC质心不一致：{key}")
        q, area, chord, span = first["Dynamic Pressure (kPa)"]*1000, first["Sref (m2)"], first["Cref (m)"], first["Bref (m)"]
        c0, da, bracket = curve_at([r for r in rows if r["Beta (deg)"] == 0], trim, 0)
        cb, _, _ = curve_at([r for r in rows if r["Beta (deg)"] == 2], trim, 2)
        c0 = shift_coefficients(c0, source_ref, target_ref, span, chord)
        da = shift_coefficients(da, source_ref, target_ref, span, chord)
        cb = shift_coefficients(cb, source_ref, target_ref, span, chord)
        db = [(y-x)/math.radians(2) for x, y in zip(c0, cb)]
        cm, cp, cap = (shift_coefficients(control_at(controls[key][c]), reference_point(controls[key][c]["CG"]),
                                       target_ref, span, chord) for c in ((-15, 0), (15, 0), (0, 10)))
        required_cl = load_factor*mass_kg*GRAVITY_M_S2/(q*area)
        error = q*area*c0[0]-load_factor*mass_kg*GRAVITY_M_S2
        max_lift_error = max(max_lift_error, abs(error))
        if abs(error) > 1e-5:
            raise ValueError(f"参考点不能复现既定n_z升力平衡：{key}/{error}N")
        no_beta_response = all(len({r[c] for r in rows if r["Alpha (deg)"] == alpha}) == 1
                               for alpha in alphas for c in ("CFy", "CMx", "CMz"))
        no_beta_response_count += int(no_beta_response)
        messages = ["定常局部模型；工程精度未独立验证"]
        if c0[1] < 0:
            messages.append("CD<0：原值保留，需复核")
        if no_beta_response:
            messages.append("原生侧滑无响应：模型页三个beta导数留空，原差分保留在静态导数页")
        quality = "；".join(messages)
        forces = [q*area*c for c in c0[3:6]]
        moments = [q*area*length*c for length, c in zip((span, chord, span), c0[6:9])]
        refs.append([sid, *shape["parameters"], height, mach, first["rho (kg/m3)"], first["a (m/s)"], mach*first["a (m/s)"], q,
                     area, chord, span, *target_ref, trim, math.radians(trim), 0.0, mass_kg, *c0,
                     *forces, *moments, required_cl, error, quality])
        for i, coefficient in enumerate(MODEL_COEFFICIENTS):
            static.append([sid, height, mach, trim, coefficient, c0[i], da[i], *bracket, db[i], 2.0,
                           "攻角：风轴线性插值后旋转的局部每rad斜率；力矩线性斜率。侧滑：0→2deg单侧差分"])
            central = (cp[i]-cm[i])/(2*hde)
            minus, plus = (c0[i]-cm[i])/hde, (cp[i]-c0[i])/hde
            quadratic = (cp[i]+cm[i]-2*c0[i])/(hde*hde)
            aileron = (cap[i]-c0[i])/hda
            effects.append([sid, height, mach, trim, coefficient, c0[i], cm[i], cp[i], cap[i],
                            15.0, 10.0, central, minus, plus, quadratic, aileron,
                            "升降舵±15deg宽区间差分；副翼0→+10deg单侧差分；beta=0；不是已验证的微小扰动导数"])
        parameters = []
        for c in ("CX", "CZ", "Cm"):
            i = MODEL_COEFFICIENTS.index(c)
            parameters.extend((c0[i], da[i], (cp[i]-cm[i])/(2*hde)))
        for c in ("CY", "Cl", "Cn"):
            i = MODEL_COEFFICIENTS.index(c)
            parameters.extend((None if no_beta_response else db[i], (cap[i]-c0[i])/hda))
        model_rows.append([sid, *shape["parameters"], height, mach, trim, math.radians(trim), mass_kg,
                           *target_ref, area, chord, span, q, *parameters,
                           "侧滑导数待复核" if no_beta_response else "局部线性近似", quality])
    lookup_headers = [*condition_headers, *EXTRA_HEADERS, *FRD, "Xref_A (m)", "Yref_A (m)", "Zref_A (m)", "质量提示"]
    def lookup_rows(rows):
        result = []
        for r in rows:
            current_ref = tuple(point_lookup[(r["外形序号"], r["H (km)"], r["Ma"])]["cg_m"])
            shifted = shift_coefficients([r[c] for c in ("CL", "CD", "CS")]+native_frd(r),
                                         reference_point(r["CG"]), current_ref, r["Bref (m)"], r["Cref (m)"])
            result.append([*(r[h] for h in (*condition_headers, *EXTRA_HEADERS)), *shifted[3:], *current_ref,
                           "CD<0，原值保留，需复核" if r["CD"] < 0 else "未独立验证工程精度"])
        return result
    notes = [
        ["标识", identifier], ["数据状态", "STATIC_CONTROL_ONLY；已生成定常查表、参考点与静态/控制差分；不是完整飞行模型验证"],
        ["来源零舵偏", str(zero_source)], ["来源舵偏", str(delta_source)],
        ["覆盖", f"{len(shapes)}外形，{len(refs)}高度/Ma参考点；{len(zero_rows)}零舵偏行，{len(delta_rows)}舵偏行"],
        ["当前质量/质心", f"mass={mass_kg!r}kg；rCGBASIC={target_ref!r}m；来自{settings_source}"],
        ["参考点", "零舵偏原生力矩关于源CG列所示原点；新舵偏原生力矩已关于指定BASIC质心。汇总的FRD力矩统一关于指定质心；新舵偏不重复迁移" if identifier == IDENTIFIER else "零舵偏和舵偏分别按源CG列给出的参考点迁移到目标BASIC质心；源参考点与目标相同时迁移量为零，不重复迁移"],
        ["轴系", "A为原网格基本系：X向尾、Y向右、Z向上；B为机体FRD：前/右/下。S=diag(-1,1,-1)，F_B=S F_A，M_B=S M_A"],
        ["六系数", "CX=-CFx，CY=CFy，CZ=-CFz；Cl=-CMx，Cm=CMy，Cn=-CMz。Cl是小写l的滚转系数，区别于升力CL"],
        ["维度", "系数均无量纲；攻角/舵偏同时注明deg/rad；导数均每rad，二阶导数每rad²；动压为Pa"],
        ["有量纲力", "F_B=q(Pa)*Sref*[CX,CY,CZ]；输出FX0/FY0/FZ0单位N"],
        ["有量纲力矩", "M_CG,B=q*Sref*diag(Bref,Cref,Bref)*[Cl,Cm,Cn]；L0_ref/M0_ref/N0_ref单位N·m，ref为当前Xref_A/Yref_A/Zref_A所示质心"],
        ["质心迁移", "d_B=S*(r_ref,A-r_CG,A)，单位m；M_CG,B=M_ref,B+cross(d_B,F_B)。真实质心由模型按各构型提供"],
        ["系数迁移", "C_M,CG=C_M,ref+diag(Bref,Cref,Bref)^(-1)*cross(d_B,C_F,B)。迁移导数时对各力系数导数应用同式（几何/参考量固定）"],
        ["力的插值", "参考点/差分采用CL/CD/CS随alpha分段线性插值，再按查询alpha、beta旋转为FRD力。原始查表页的FRD为原生六分量直接变号"],
        ["风轴旋转", "a=alpha，b=beta，均rad；CX=CL*sin(a)-CD*cos(a)*cos(b)-CS*cos(a)*sin(b)；CY=-CD*sin(b)+CS*cos(b)；CZ=-CL*cos(a)-CD*sin(a)*cos(b)-CS*sin(a)*sin(b)"],
        ["alpha_trim", f"按本批质量{mass_kg!r}kg、g={GRAVITY_M_S2}m/s²，从零舵偏原CL重算beta=0、L=mg。没有联立Cm=0求舵偏。源查表页的原alpha_trim保留为历史来源值，当前值以模型/参考点页为准"],
        ["攻角斜率", "选择包住alpha_trim的相邻alpha区间；风轴线性斜率转换为每rad并加入旋转矩阵的导数。落在节点时取右区间，末节点取左区间；不外推"],
        ["侧滑斜率", "同alpha_trim、beta0与beta2deg之差除以rad(2)。按用户左右对称假设对横侧向增量作奇延拓；不是额外计算的负侧滑样本"],
        ["舵效一次项", "h=rad(15)，k_e=(C(+15)-C(-15))/(2h)；k_e_minus=(C0-C(-15))/h；k_e_plus=(C(+15)-C0)/h"],
        ["舵效二次项", "k_ee=(C(+15)+C(-15)-2C0)/h²；在该alpha_trim/beta0处，C≈C0+k_e*delta_e+0.5*k_ee*delta_e²可复现三个采样点；delta_e用rad，区间±15deg"],
        ["副翼舵效", "k_a=(C(+10)-C0)/rad(10)；正副翼定义为左+10、右−10deg。横侧向增量按用户对称假设作奇延拓；不验证舵间耦合或远离参考攻角的舵效"],
        ["参考量", "每个外形分别使用零舵偏Sref/Cref/Bref；其三种舵偏沿用同一参考量；不跨外形混用"],
        ["插值边界", "按外形及高度/Ma配对使用。Ma与H联动，仅五条配对状态；不能据此独立辨识固定高度的Mach导数，不作超范围外推"],
        ["模型参数", "模型系数页一行对应一个外形/高度/Ma，提供CX0/CX_alpha/CX_delta_e、CZ0/CZ_alpha/CZ_delta_e、Cm0/Cm_alpha/Cm_delta_e、CY_beta/CY_delta_a、Cl_beta/Cl_delta_a、Cn_beta/Cn_delta_a共15项"],
        ["纵向公式", "CX=CX0+CX_alpha*(alpha-alpha_trim)+CX_delta_e*delta_e；CZ、Cm同式。alpha及舵偏均用rad；下标0是alpha_trim、零舵偏值"],
        ["横侧向公式", "CY=CY_beta*beta+CY_delta_a*delta_a；Cl、Cn同式。去除原始零输入偏置后采用奇对称增量，原始偏置仍保留在参考点/差分页；不静默修改源数据"],
        ["侧滑无响应", "若源CFy/CMx/CMz在所有侧滑角下均相同，模型页三个beta导数留空并标记待复核，避免把方法无响应视为可信物理零；静态导数页保留计算所得差分"],
        ["模型范围", "按用户指定不含方向舵或动导数，不将其列为本模型缺项；惯量/动力与完整力矩配平不在本数据汇总范围"],
        ["质量提示", "负CD保持源文件原值并标记；需结合气动方法、网格/法向、压力/黏性分量及校正来源审查。文件提取完整不等于工程精度合格"],
        ["适用范围", "用于定常刚性气动查询和当前舵偏范围的差分研究；不能据此宣布全六自由度稳定性或闭环性能已验证"],
        ["模型接口", "本表力矩已统一到指定质心，不得再次施加原点到质心的转移。现有matlab/rigid6dof读取器要求原点力矩，未在本任务中改动；后续接入须核对该断言/转移逻辑"],
        ["依据", "本项目MATLAB/sixdof/sixdof_rigid_wrench.m与sixdof_build.m的轴系/尺度；本机CBAERO_Manual.pdf第20–21页的xyz/lmn定义"],
        ["参考点使用依据", "MathWorks Aerodynamic Forces and Moments：已经关于CG的力矩不得重复迁移；https://www.mathworks.com/help/aeroblks/aerodynamicforcesandmoments.html"]]
    if per_shape:
        for note in notes:
            if note[0] == "当前质量/质心":
                note[1] = "逐构型结构BDF回读的材料自重kg、BASIC质心m；同构型跨Mach共用；不含燃油/设备等额外质量预算"
            elif note[0] == "alpha_trim":
                note[1] = "逐构型mass与各Mach n_z求q*Sref*CL=n_z*mass*g；Ma0.6/1.4/4为1.0，Ma8为0.89，Ma12为0.75；不外推，不联立Cm=0"
    if identifier == BASE_IDENTIFIER:
        notes.insert(5, ["构型参数", "Lhead/Hbody/Wbody为Sculptor原生毫米位移增量；0号为原始参考，1～60为基准DOE；与翼/尾变构参数数据分开保存"])
    sheets = [
        dict(name="模型系数", headers=["外形序号", *parameter_columns, "H (km)", "Ma", "alpha_trim (deg)", "alpha0 (rad)", "mass (kg)", "Xref_A (m)", "Yref_A (m)", "Zref_A (m)", "Sref (m2)", "Cref (m)", "Bref (m)", "q (Pa)", *PARAMETERS, "适用状态", "质量提示"], rows=model_rows),
        dict(name="参考点系数", headers=["外形序号", *parameter_columns, "H (km)", "Ma", "rho (kg/m3)", "a (m/s)", "V (m/s)", "q (Pa)", "Sref (m2)", "Cref (m)", "Bref (m)", "Xref_A (m)", "Yref_A (m)", "Zref_A (m)", "alpha_trim (deg)", "alpha0 (rad)", "beta0 (deg)", "mass (kg)", *MODEL_COEFFICIENTS, "FX0 (N)", "FY0 (N)", "FZ0 (N)", "L0_ref (Nm)", "M0_ref (Nm)", "N0_ref (Nm)", "CL_required", "lift_balance_error (N)", "质量提示"], rows=refs),
        dict(name="静态导数", headers=["外形序号", "H (km)", "Ma", "alpha_trim (deg)", "系数", "C0", "dC_dalpha (1/rad)", "alpha_low (deg)", "alpha_high (deg)", "dC_dbeta_right (1/rad)", "beta_step (deg)", "方法说明"], rows=static),
        dict(name="舵效差分", headers=["外形序号", "H (km)", "Ma", "alpha_trim (deg)", "系数", "C0", "C_De_m15", "C_De_p15", "C_Da_p10", "delta_e_step (deg)", "delta_a_step (deg)", "dC_dde (1/rad)", "dC_dde_minus (1/rad)", "dC_dde_plus (1/rad)", "d2C_dde2 (1/rad2)", "dC_dda_plus (1/rad)", "方法说明"], rows=effects),
        dict(name="零舵偏查表", headers=lookup_headers, rows=lookup_rows(zero_rows)),
        dict(name="舵偏查表", headers=lookup_headers, rows=lookup_rows(delta_rows)),
        dict(name="数据说明", headers=["项目", "说明"], rows=notes, widths=[30, 155], wrapText=True)]
    if identifier == BASE_IDENTIFIER:
        for sheet in sheets:
            if "CG" in sheet["headers"] or sheet["name"] in ("模型系数", "参考点系数"):
                sheet["widths"] = [85 if header == "CG" else 155 if header == "质量提示" and sheet["name"] in ("模型系数", "参考点系数") else None for header in sheet["headers"]]
    summary = dict(stage=identifier, state="DATA_GENERATED_WITH_LIMITATIONS", shapes=len(shapes), reference_points=len(refs),
                   zero_rows=len(zero_rows), delta_rows=len(delta_rows), static_derivative_rows=len(static),
                   control_derivative_rows=len(effects), model_parameter_columns=len(PARAMETERS),
                   mass_kg=mass_kg, cg_basic_m=list(target_ref), lateral_no_beta_response_points=no_beta_response_count,
                   blank_model_beta_derivatives=3*no_beta_response_count,
                   negative_cd_zero_rows=sum(r["CD"] < 0 for r in zero_rows),
                   negative_cd_delta_rows=sum(r["CD"] < 0 for r in delta_rows),
                   max_lift_balance_error_N=max_lift_error,
                   moment_reference="specified_BASIC_CG", angular_derivative_unit="1/rad")
    if per_shape:
        masses = [p["mass_kg"] for p in point_lookup.values()]
        summary.update(mass_kg=None, cg_basic_m=None, mass_range_kg=[min(masses), max(masses)],
                       mass_definition="per_shape_structural_material_self_weight",
                       load_factors_by_mach={str(p["mach"]): p.get("load_factor", 1.0) for p in point_lookup.values()})
        for name in ("模型系数", "参考点系数"):
            sheet = next(s for s in sheets if s["name"] == name)
            sheet["headers"].append("n_z")
            sheet["rows"] = [r+[point_lookup[(r[0], r[1+len(parameter_columns)], r[2+len(parameter_columns)])].get("load_factor", 1.0)] for r in sheet["rows"]]
    return sheets, summary


def save_workbook(output, sheets, sources, replace_managed=False, identifier=IDENTIFIER):
    """只更新可识别的本工具输出；回读成功后保留一份旧表，再原子替换。"""
    from openpyxl import load_workbook
    reject_input_overwrite(output, sources)
    if not output.exists() or book_matches(output, sheets):
        write_book(output, sheets, sources)
        return None
    if not replace_managed:
        raise FileExistsError(f"已有输出不同；可用--replace-managed保留旧表后更新本工具生成的结果：{output}")
    book = load_workbook(output, read_only=True, data_only=True)
    try:
        identifiers = {r[1] for r in book["数据说明"].values if len(r) > 1 and r[0] == "标识"} if "数据说明" in book.sheetnames else set()
        accepted = (identifier, "MAX37B_RIGID_STATIC_CONTROL_AERO_V1") if identifier == IDENTIFIER else (identifier,)
        if not identifiers.intersection(accepted):
            raise FileExistsError(f"输出不是本工具可识别的工作簿，未覆盖：{output}")
    finally:
        book.close()
    before = output.stat().st_size, output.stat().st_mtime_ns
    archive = output.parent/"results_analysis"/(output.stem+"_previous.xlsx")
    if archive.exists() and not filecmp.cmp(output, archive, shallow=False):
        raise FileExistsError(f"旧表保存位置已有不同历史文件，未覆盖：{archive}；请另指定-o路径或先整理历史文件")
    with TemporaryDirectory(dir=output.parent, prefix=".max37b_aero_") as directory:
        prepared = Path(directory)/output.name
        write_book(prepared, sheets, sources)
        if before != (output.stat().st_size, output.stat().st_mtime_ns):
            raise RuntimeError("导出期间原输出发生变化，未替换")
        if not archive.exists():
            oldcopy = Path(directory)/"previous.xlsx"
            shutil.copy2(output, oldcopy)
            if not filecmp.cmp(oldcopy, output, shallow=False):
                raise RuntimeError("旧工作簿保存校验失败，未替换")
            archive.parent.mkdir(parents=True, exist_ok=True)
            oldcopy.replace(archive)
        prepared.replace(output)
    print(f"[保留旧表] {archive}\n[更新] {output}", flush=True)
    return archive


def read_base_inputs(zero_root, delta_root, doe, zero_conditions, delta_conditions):
    from ma37b_base_workflow import BODY_COLUMNS, load_config, verified_shapes, trimmed_points
    zero_config, delta_config = load_config(zero_root), load_config(delta_root)
    if zero_config["mode"] != "base" or delta_config["mode"] != "delta" or Path(delta_config["source_root"]).resolve() != zero_root:
        raise ValueError("基准汇总需要配对的base/delta流程，舵偏source_root必须指向本轮基准目录")
    for config, conditions in ((zero_config, zero_conditions), (delta_config, delta_conditions)):
        if tuple(config["columns"]) != BODY_COLUMNS or Path(config["doe"]).resolve() != doe or Path(config["conditions"]).resolve() != conditions:
            raise ValueError("基准流程的参数列、DOE或工况文件与命令行输入不一致")
    if zero_config.get("structure_config") != delta_config.get("structure_config"):
        raise ValueError("基准与舵偏流程的结构质量来源不一致")
    if zero_config["mass_kg"] != delta_config["mass_kg"] or zero_config["cg_basic_m"] != delta_config["cg_basic_m"]:
        raise ValueError("基准与舵偏流程的质量/质心不一致")
    shapes = verified_shapes(zero_config)
    verified_shapes(delta_config)
    trimmed = trimmed_points(zero_config)
    settings = dict(mass_kg=zero_config["mass_kg"], cg_basic_m=zero_config["cg_basic_m"], per_shape_mass=bool(zero_config.get("structure_config")))
    points = {shape["name"]: [dict(point, mass_kg=point.get("mass_kg", settings["mass_kg"])) for point in trimmed[shape["id"]]] for shape in shapes}
    return shapes, settings, points


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero", type=Path, default=DEFAULT_COEFFICIENTS)
    parser.add_argument("--delta", type=Path, default=DEFAULT_DELTA/"results_analysis/MAX37B_DOE_BGparam_Delta_coefficients.xlsx")
    parser.add_argument("--doe", type=Path, default=DEFAULT_DOE)
    parser.add_argument("--zero-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--zero-conditions", type=Path, default=DATA_DIR/"MAX37B计算工况.xlsx")
    parser.add_argument("--delta-conditions", type=Path, default=DATA_DIR/"MAX37B计算工况_Delta.xlsx")
    parser.add_argument("-o", "--output", type=Path, default=DATA_DIR/"MAX37B_AeroCoefficients.xlsx")
    parser.add_argument("--replace-managed", action="store_true", help="仅更新本工具生成的不同输出，旧表保存在results_analysis/*_previous.xlsx")
    parser.add_argument("--base-workflow", action="store_true", help="读取基准优化base/delta流程配置，使用Lhead/Hbody/Wbody参数及其质量/质心")
    args = parser.parse_args(argv)
    try:
        zero, delta, doe, zero_root, zero_conditions, delta_conditions, output = (p.resolve() for p in
            (args.zero, args.delta, args.doe, args.zero_root, args.zero_conditions, args.delta_conditions, args.output))
        print("[读取] 核对零舵偏/舵偏提取表与DOE及源工况", flush=True)
        parameter_columns, condition_headers = MORPH_COLUMNS, OUTPUT_HEADERS
        identifier, settings_source = IDENTIFIER, "舵偏批次delta_preparation.json"
        sources = (zero, delta, doe, zero_conditions, delta_conditions)
        if args.base_workflow:
            from ma37b_base_workflow import BODY_COLUMNS, condition_headers as base_headers, load_config
            parameter_columns, condition_headers = BODY_COLUMNS, base_headers(load_config(zero_root))
            identifier = BASE_IDENTIFIER
            settings_source = "基准/舵偏workflow_config.json与各构型structure/results_analysis/mass_properties.json；新基准逐构型质量/质心"
            sources += (DATA_DIR/"MAX37B_AeroCoefficients.xlsx",)
            reject_input_overwrite(output, sources)
            if zero != zero_root/"results_analysis"/(zero_root.name+"_coefficients.xlsx") or delta != delta.parent.parent/"results_analysis"/(delta.parent.parent.name+"_coefficients.xlsx"):
                raise ValueError("基准汇总必须使用对应流程根目录下的同名_coefficients.xlsx提取表")
            shapes, settings, points = read_base_inputs(zero_root, delta.parent.parent, doe, zero_conditions, delta_conditions)
        else:
            shapes = read_shapes(doe, zero_root)
            settings = preparation_settings(delta.parent.parent)
            points = read_trim_points(shapes, zero_conditions, zero, settings["mass_kg"], settings["cg_basic_m"])
        if settings.get("per_shape_mass"):
            print("[质量/质心] 逐构型结构BDF材料自重及BASIC质心；按各工况n_z求升力平衡", flush=True)
        else:
            print(f"[质量/质心] {settings['mass_kg']!r} kg；BASIC {tuple(settings['cg_basic_m'])!r} m", flush=True)
        zero_rows, residual0 = checked_rows(zero, zero_conditions, shapes, parameter_columns, condition_headers)
        delta_rows, residual1 = checked_rows(delta, delta_conditions, shapes, parameter_columns, condition_headers)
        print(f"[计算] {len(shapes)}外形；零舵偏{len(zero_rows)}行，舵偏{len(delta_rows)}行", flush=True)
        sheets, summary = make_sheets(zero_rows, delta_rows, shapes, points, zero, delta,
                                      parameter_columns, condition_headers, identifier, settings_source)
        summary.update(output=str(output), zero_source=str(zero), delta_source=str(delta),
                       max_native_wind_body_residual=max(residual0, residual1))
        archive = save_workbook(output, sheets, sources, args.replace_managed, identifier)
        if archive:
            summary["previous_workbook"] = str(archive)
        result_dir = output.parent/"results_analysis"
        result_dir.mkdir(exist_ok=True)
        summary_name = "ma37b_base_aero_summary.json" if args.base_workflow else "max37b_aero_summary.json"
        (result_dir/summary_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        description = result_dir/"文件说明.txt"
        previous = description.read_text(encoding="utf-8") if description.exists() else ""
        prefix = "MA37B基准构型气动数据：" if args.base_workflow else "MAX37B六自由度气动数据："
        lines = [line for line in previous.splitlines() if not line.startswith(prefix)]
        lines.append(prefix+str(output)+f"包含15项模型参数、关于当前BASIC质心的FRD参考系数/静态/舵效差分与源查表；{summary_name}记录质量/质心、覆盖与源数据限制。*_previous.xlsx仅保留被替换的旧汇总表，不作当前输入。")
        description.write_text("\n".join(lines)+"\n", encoding="utf-8")
        mass_description = ("逐构型结构材料自重/BASIC质心；各工况n_z见模型/参考点页" if summary["mass_kg"] is None else f"mass={summary['mass_kg']!r}kg；rCGBASIC={summary['cg_basic_m']!r}m")
        record_stage(output.parent, "基准构型刚性六自由度气动数据" if args.base_workflow else "刚性六自由度气动数据", [
            f"状态：{summary['state']}；采用父级：{output.parent}；输出：{output}",
            f"入口：{Path(__file__).resolve()}；汇总：{result_dir/summary_name}",
            f"来源零舵偏：{zero}；来源舵偏：{delta}；本次仅读取实际结果，原生网格/方法/求解容差沿用来源，本次未改动或求解",
            f"{len(shapes)}外形；{summary['reference_points']}参考点；{len(zero_rows)}零舵偏、{len(delta_rows)}舵偏行；角导数每rad",
            f"{mass_description}；力矩统一到各构型BASIC质心，不重复迁移；alpha_trim按质量和工况n_z重算L=n_z*mg",
            f"模型系数页{summary['reference_points']}行，每行15参数，构型参数列为{parameter_columns}；攻角使用alpha-alpha_trim；横侧向采用去偏置奇对称增量；{summary['lateral_no_beta_response_points']}组原生侧滑无响应的beta模型参数留空待复核",
            f"用户指定模型不含方向舵/动导数，不将其列为缺项；负CD：零舵偏{summary['negative_cd_zero_rows']}行、舵偏{summary['negative_cd_delta_rows']}行，保留并提示",
            "零舵偏/Delta项目目录为本次结果来源；Sculptor、CBSETUP及CBAERO阶段本次未参与执行；其他既有目录本次未参与"])
        print(f"[完成] {summary['reference_points']}参考点；{summary['static_derivative_rows']}静态导数行、{summary['control_derivative_rows']}舵效行", flush=True)
        print(f"[模型参数] {summary['model_parameter_columns']}列；{summary['lateral_no_beta_response_points']}组侧滑无响应，模型beta导数留空待复核；全部差分保留在静态导数页。", flush=True)
        print(f"[数据提示] 负CD源数据：零舵偏{summary['negative_cd_zero_rows']}行、舵偏{summary['negative_cd_delta_rows']}行；详见数据说明。", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, ImportError, subprocess.SubprocessError) as exc:
        print(f"[错误] 刚性气动数据生成失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
