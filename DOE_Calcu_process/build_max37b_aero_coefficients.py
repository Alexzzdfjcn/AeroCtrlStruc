#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""组合零舵偏与舵偏数据，生成刚性六自由度模型的定常气动/舵效数据表。"""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys

from extract_cbaero_coefficients import COEFFICIENTS, EXTRA_HEADERS, MASS_KG, GRAVITY_M_S2, SUCCESS
from extract_max37b_delta_coefficients import same_value, write_book
from max37b_common import (DATA_DIR, DEFAULT_DOE, DEFAULT_ROOT, MORPH_COLUMNS, OUTPUT_HEADERS,
    integer, number, parameter_key, read_shapes, read_table, record_stage)
from prepare_max37b_delta import DEFAULT_COEFFICIENTS, DEFAULT_DELTA, VARIANTS, read_trim_points

FRD = ("CX", "CY", "CZ", "Cl", "Cm", "Cn")
MODEL_COEFFICIENTS = ("CL", "CD", "CS", *FRD)
IDENTIFIER = "MAX37B_RIGID_STATIC_CONTROL_AERO_V1"


def wind_to_frd(wind, alpha, beta):
    """风轴CL/CD/CS -> 前/右/下机体力系数；角度为rad。"""
    lift, drag, side = wind
    ca, sa, cb, sb = math.cos(alpha), math.sin(alpha), math.cos(beta), math.sin(beta)
    return (lift*sa-drag*ca*cb-side*ca*sb, -drag*sb+side*cb,
            -lift*ca-drag*sa*cb-side*sa*sb)


def native_frd(row):
    return [-row["CFx"], row["CFy"], -row["CFz"], -row["CMx"], row["CMy"], -row["CMz"]]


def checked_rows(path, conditions, shapes):
    headers, rows = read_table(path, (*OUTPUT_HEADERS, *EXTRA_HEADERS))
    if headers != (*OUTPUT_HEADERS, *EXTRA_HEADERS):
        raise ValueError(f"提取表必须为原17列加14列提取信息：{path}")
    _, source = read_table(conditions, OUTPUT_HEADERS)
    originals = {integer(r["序号"], "源序号", allow_zero=True): r for r in source}
    lookup = {s["key"]: s for s in shapes}
    seen, residual = set(), 0.0
    for row in rows:
        serial = integer(row["序号"], "序号", allow_zero=True)
        if serial in seen or serial not in originals or row["提取状态"] != SUCCESS:
            raise ValueError(f"提取表序号重复、未匹配或未完整：{path}/{serial}")
        seen.add(serial)
        for column in OUTPUT_HEADERS:
            valid = (str(row[column]).replace(" ", "") == str(originals[serial][column]).replace(" ", "")) if column == "CG" else same_value(row[column], originals[serial][column])
            if not valid:
                raise ValueError(f"提取表与工况表不一致：{path}/{serial}/{column}")
        key = parameter_key(row[c] for c in MORPH_COLUMNS)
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


def make_sheets(zero_rows, delta_rows, shapes, points, zero_source, delta_source):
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
    refs, static, effects = [], [], []
    max_lift_error = 0.0
    hde, hda = math.radians(15), math.radians(10)
    shape_lookup = {s["id"]: s for s in shapes}
    for key, rows in sorted(groups.items()):
        sid, height, mach = key
        shape, first = shape_lookup[sid], rows[0]
        trim = first["alpha_trim"]
        alphas, betas = sorted({r["Alpha (deg)"] for r in rows}), sorted({r["Beta (deg)"] for r in rows})
        if len(rows) != len(alphas)*len(betas) or {(r["Alpha (deg)"], r["Beta (deg)"]) for r in rows} != set(product(alphas, betas)):
            raise ValueError(f"零舵偏攻角/侧滑角组合缺失或重复：{key}")
        if betas != [0, 2, 5]:
            raise ValueError(f"当前单侧侧滑差分口径要求beta=0/2/5deg：{key}/{betas}")
        if set(controls[key]) != {(de, da) for _, de, da in VARIANTS}:
            raise ValueError(f"舵偏工况必须为(-15,0)/(15,0)/(0,10)：{key}")
        for r in (*rows, *controls[key].values()):
            for column in (*MORPH_COLUMNS, "Sref (m2)", "Cref (m)", "Bref (m)", "H (km)", "rho (kg/m3)", "a (m/s)", "Ma", "Dynamic Pressure (kPa)", "alpha_trim", "CG"):
                if not same_value(r[column], first[column]):
                    raise ValueError(f"同组参考量/升力平衡攻角不一致：{key}/{column}")
        for r in controls[key].values():
            if not same_value(r["Alpha (deg)"], trim) or r["Beta (deg)"] != 0:
                raise ValueError(f"舵偏数据未位于源alpha_trim/beta0：{key}")
        c0, da, bracket = curve_at([r for r in rows if r["Beta (deg)"] == 0], trim, 0)
        cb, _, _ = curve_at([r for r in rows if r["Beta (deg)"] == 2], trim, 2)
        db = [(y-x)/math.radians(2) for x, y in zip(c0, cb)]
        cm, cp, cap = (control_at(controls[key][c]) for c in ((-15, 0), (15, 0), (0, 10)))
        q, area, chord, span = first["Dynamic Pressure (kPa)"]*1000, first["Sref (m2)"], first["Cref (m)"], first["Bref (m)"]
        required_cl = MASS_KG*GRAVITY_M_S2/(q*area)
        error = q*area*c0[0]-MASS_KG*GRAVITY_M_S2
        max_lift_error = max(max_lift_error, abs(error))
        if abs(error) > 1e-5:
            raise ValueError(f"参考点不能复现既定1g升力平衡：{key}/{error}N")
        quality = "CD<0：原值保留，使用前需复核气动方法/法向及黏性贡献" if c0[1] < 0 else "定常数据；工程精度未独立验证"
        forces = [q*area*c for c in c0[3:6]]
        moments = [q*area*length*c for length, c in zip((span, chord, span), c0[6:9])]
        refs.append([sid, *shape["parameters"], height, mach, first["rho (kg/m3)"], first["a (m/s)"], mach*first["a (m/s)"], q,
                     area, chord, span, 0.0, 0.0, 0.0, trim, math.radians(trim), 0.0, MASS_KG, *c0,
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
    lookup_headers = [*OUTPUT_HEADERS, *EXTRA_HEADERS, *FRD, "质量提示"]
    def lookup_rows(rows):
        return [[*(r[h] for h in (*OUTPUT_HEADERS, *EXTRA_HEADERS)), *native_frd(r),
                 "CD<0，原值保留，需复核" if r["CD"] < 0 else "未独立验证工程精度"] for r in rows]
    missing = []
    for variable in ("p_hat=p*Bref/(2V)", "q_hat=q*Cref/(2V)", "r_hat=r*Bref/(2V)", "alpha_dot_hat=alpha_dot*Cref/(2V)", "beta_dot_hat=beta_dot*Bref/(2V)", "delta_r (rad)"):
        for coefficient in FRD:
            missing.append([coefficient, variable, None, "未提供", "现有定常零角速度/无方向舵样本不能辨识；不可默认置零"])
    notes = [
        ["标识", IDENTIFIER], ["数据状态", "STATIC_CONTROL_ONLY；已生成定常查表、参考点与静态/控制差分；不是完整飞行模型验证"],
        ["来源零舵偏", str(zero_source)], ["来源舵偏", str(delta_source)],
        ["覆盖", f"{len(shapes)}外形，{len(refs)}高度/Ma参考点；{len(zero_rows)}零舵偏行，{len(delta_rows)}舵偏行"],
        ["参考点", "原生CG列在本批次实际代表共同力矩参考点r_ref,A=(0,0,0)m；不代表各构型真实质心"],
        ["轴系", "A为原网格基本系：X向尾、Y向右、Z向上；B为机体FRD：前/右/下。S=diag(-1,1,-1)，F_B=S F_A，M_B=S M_A"],
        ["六系数", "CX=-CFx，CY=CFy，CZ=-CFz；Cl=-CMx，Cm=CMy，Cn=-CMz。Cl是小写l的滚转系数，区别于升力CL"],
        ["维度", "系数均无量纲；攻角/舵偏同时注明deg/rad；导数均每rad，二阶导数每rad²；动压为Pa"],
        ["有量纲力", "F_B=q(Pa)*Sref*[CX,CY,CZ]；输出FX0/FY0/FZ0单位N"],
        ["有量纲力矩", "M_ref,B=q*Sref*diag(Bref,Cref,Bref)*[Cl,Cm,Cn]；输出L0/M0/N0单位N·m，仍关于原参考点"],
        ["质心迁移", "d_B=S*(r_ref,A-r_CG,A)，单位m；M_CG,B=M_ref,B+cross(d_B,F_B)。真实质心由模型按各构型提供"],
        ["系数迁移", "C_M,CG=C_M,ref+diag(Bref,Cref,Bref)^(-1)*cross(d_B,C_F,B)。迁移导数时对各力系数导数应用同式（几何/参考量固定）"],
        ["力的插值", "参考点/差分采用CL/CD/CS随alpha分段线性插值，再按查询alpha、beta旋转为FRD力。原始查表页的FRD为原生六分量直接变号"],
        ["风轴旋转", "a=alpha，b=beta，均rad；CX=CL*sin(a)-CD*cos(a)*cos(b)-CS*cos(a)*sin(b)；CY=-CD*sin(b)+CS*cos(b)；CZ=-CL*cos(a)-CD*sin(a)*cos(b)-CS*sin(a)*sin(b)"],
        ["alpha_trim", f"固定质量{MASS_KG}kg，g={GRAVITY_M_S2}m/s²；beta=0、L=mg。没有联立Cm=0求舵偏，不是完整纵向/六自由度配平"],
        ["攻角斜率", "选择包住alpha_trim的相邻alpha区间；风轴线性斜率转换为每rad并加入旋转矩阵的导数。落在节点时取右区间，末节点取左区间；不外推"],
        ["侧滑斜率", "同alpha_trim、beta0与beta2deg之差除以rad(2)。原数据仅beta=0/2/5deg，不假定负侧滑对称性，不冒充中心导数"],
        ["舵效一次项", "h=rad(15)，k_e=(C(+15)-C(-15))/(2h)；k_e_minus=(C0-C(-15))/h；k_e_plus=(C(+15)-C0)/h"],
        ["舵效二次项", "k_ee=(C(+15)+C(-15)-2C0)/h²；在该alpha_trim/beta0处，C≈C0+k_e*delta_e+0.5*k_ee*delta_e²可复现三个采样点；delta_e用rad，区间±15deg"],
        ["副翼舵效", "k_a=(C(+10)-C0)/rad(10)；正副翼定义为左+10、右−10deg。仅有正向样本，不验证负向、舵间耦合或远离参考攻角的舵效"],
        ["参考量", "每个外形分别使用零舵偏Sref/Cref/Bref；其三种舵偏沿用同一参考量；不跨外形混用"],
        ["插值边界", "按外形及高度/Ma配对使用。Ma与H联动，仅五条配对状态；不能据此独立辨识固定高度的Mach导数，不作超范围外推"],
        ["尚缺数据", "未提供导数页的数值为空，均不可默认补零；真实质心/惯量、动力模型与完整力矩配平由后续建模提供"],
        ["质量提示", "负CD保持源文件原值并标记；需结合气动方法、网格/法向、压力/黏性分量及校正来源审查。文件提取完整不等于工程精度合格"],
        ["适用范围", "用于定常刚性气动查询和当前舵偏范围的差分研究；不能据此宣布全六自由度稳定性或闭环性能已验证"],
        ["模型接口", "现有MATLAB/sixdof读取器固定90工况/单外形格式，不能直接读取本61外形工作簿；后续模型按本表字段接入"],
        ["依据", "本项目MATLAB/sixdof/sixdof_rigid_wrench.m与sixdof_build.m的轴系/尺度；本机CBAERO_Manual.pdf第20–21页的xyz/lmn定义"],
        ["动态导数来源说明", "NASA Characterizing Aerodynamic Damping: https://ntrs.nasa.gov/api/citations/20180006293/downloads/20180006293.pdf"]]
    sheets = [
        dict(name="参考点系数", headers=["外形序号", *MORPH_COLUMNS, "H (km)", "Ma", "rho (kg/m3)", "a (m/s)", "V (m/s)", "q (Pa)", "Sref (m2)", "Cref (m)", "Bref (m)", "Xref_A (m)", "Yref_A (m)", "Zref_A (m)", "alpha_trim (deg)", "alpha0 (rad)", "beta0 (deg)", "mass (kg)", *MODEL_COEFFICIENTS, "FX0 (N)", "FY0 (N)", "FZ0 (N)", "L0_ref (Nm)", "M0_ref (Nm)", "N0_ref (Nm)", "CL_required", "lift_balance_error (N)", "质量提示"], rows=refs),
        dict(name="静态导数", headers=["外形序号", "H (km)", "Ma", "alpha_trim (deg)", "系数", "C0", "dC_dalpha (1/rad)", "alpha_low (deg)", "alpha_high (deg)", "dC_dbeta_right (1/rad)", "beta_step (deg)", "方法说明"], rows=static),
        dict(name="舵效差分", headers=["外形序号", "H (km)", "Ma", "alpha_trim (deg)", "系数", "C0", "C_De_m15", "C_De_p15", "C_Da_p10", "delta_e_step (deg)", "delta_a_step (deg)", "dC_dde (1/rad)", "dC_dde_minus (1/rad)", "dC_dde_plus (1/rad)", "d2C_dde2 (1/rad2)", "dC_dda_plus (1/rad)", "方法说明"], rows=effects),
        dict(name="零舵偏查表", headers=lookup_headers, rows=lookup_rows(zero_rows)),
        dict(name="舵偏查表", headers=lookup_headers, rows=lookup_rows(delta_rows)),
        dict(name="未提供导数", headers=["系数", "自变量", "导数值", "状态", "说明"], rows=missing),
        dict(name="数据说明", headers=["项目", "说明"], rows=notes, widths=[30, 155])]
    summary = dict(stage=IDENTIFIER, state="DATA_GENERATED_WITH_LIMITATIONS", shapes=len(shapes), reference_points=len(refs),
                   zero_rows=len(zero_rows), delta_rows=len(delta_rows), static_derivative_rows=len(static),
                   control_derivative_rows=len(effects), missing_derivatives=len(missing),
                   negative_cd_zero_rows=sum(r["CD"] < 0 for r in zero_rows),
                   negative_cd_delta_rows=sum(r["CD"] < 0 for r in delta_rows),
                   max_lift_balance_error_N=max_lift_error,
                   moment_reference="original_origin_not_CG", angular_derivative_unit="1/rad")
    return sheets, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero", type=Path, default=DEFAULT_COEFFICIENTS)
    parser.add_argument("--delta", type=Path, default=DEFAULT_DELTA/"results_analysis/MAX37B_DOE_BGparam_Delta_coefficients.xlsx")
    parser.add_argument("--doe", type=Path, default=DEFAULT_DOE)
    parser.add_argument("--zero-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--zero-conditions", type=Path, default=DATA_DIR/"MAX37B计算工况.xlsx")
    parser.add_argument("--delta-conditions", type=Path, default=DATA_DIR/"MAX37B计算工况_Delta.xlsx")
    parser.add_argument("-o", "--output", type=Path, default=DATA_DIR/"MAX37B_AeroCoefficients.xlsx")
    args = parser.parse_args(argv)
    try:
        zero, delta, doe, zero_root, zero_conditions, delta_conditions, output = (p.resolve() for p in
            (args.zero, args.delta, args.doe, args.zero_root, args.zero_conditions, args.delta_conditions, args.output))
        print("[读取] 核对零舵偏/舵偏提取表与DOE及源工况", flush=True)
        shapes = read_shapes(doe, zero_root)
        points = read_trim_points(shapes, zero_conditions, zero)
        zero_rows, residual0 = checked_rows(zero, zero_conditions, shapes)
        delta_rows, residual1 = checked_rows(delta, delta_conditions, shapes)
        print(f"[计算] {len(shapes)}外形；零舵偏{len(zero_rows)}行，舵偏{len(delta_rows)}行", flush=True)
        sheets, summary = make_sheets(zero_rows, delta_rows, shapes, points, zero, delta)
        summary.update(output=str(output), zero_source=str(zero), delta_source=str(delta),
                       max_native_wind_body_residual=max(residual0, residual1))
        write_book(output, sheets, (zero, delta, doe, zero_conditions, delta_conditions))
        result_dir = output.parent/"results_analysis"
        result_dir.mkdir(exist_ok=True)
        (result_dir/"max37b_aero_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        description = result_dir/"文件说明.txt"
        previous = description.read_text(encoding="utf-8") if description.exists() else ""
        prefix = "MAX37B六自由度气动数据："
        lines = [line for line in previous.splitlines() if not line.startswith(prefix)]
        lines.append(prefix+str(output)+"为原参考点FRD定常系数、每rad静态/舵效差分与原始查表；max37b_aero_summary.json记录覆盖和缺失项。真实质心未迁移，动态导数未提供，负CD保留并标记。")
        description.write_text("\n".join(lines)+"\n", encoding="utf-8")
        record_stage(output.parent, "刚性六自由度气动数据", [
            f"状态：{summary['state']}；采用父级：{output.parent}；输出：{output}",
            f"入口：{Path(__file__).resolve()}；汇总：{result_dir/'max37b_aero_summary.json'}",
            f"来源零舵偏：{zero}；来源舵偏：{delta}；本次仅读取实际结果，原生网格/方法/求解容差沿用来源，本次未改动或求解",
            f"{len(shapes)}外形；{summary['reference_points']}参考点；{len(zero_rows)}零舵偏、{len(delta_rows)}舵偏行；角导数每rad",
            "保留原力矩参考点(0,0,0)，提供FRD系数及按真实质心迁移公式；alpha_trim仅为1g升力平衡",
            f"未提供{summary['missing_derivatives']}项动态/方向舵导数，不补零；负CD：零舵偏{summary['negative_cd_zero_rows']}行、舵偏{summary['negative_cd_delta_rows']}行，保留并提示",
            "零舵偏/Delta项目目录为本次结果来源；Sculptor、CBSETUP及CBAERO阶段本次未参与执行；其他既有目录本次未参与"])
        print(f"[完成] {summary['reference_points']}参考点；{summary['static_derivative_rows']}静态导数行、{summary['control_derivative_rows']}舵效行", flush=True)
        print(f"[数据限制] 未提供动态/方向舵导数；负CD源数据：零舵偏{summary['negative_cd_zero_rows']}行、舵偏{summary['negative_cd_delta_rows']}行。详见数据说明。", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, ImportError, subprocess.SubprocessError) as exc:
        print(f"[错误] 刚性气动数据生成失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
