#!/usr/bin/env python3
"""§3.2 翼面厚度基准质量合成、4D 自洽校准与 §3.3 输入导出。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
AERO = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
DEFAULT_OUTPUT = PROJECT / 'output/MA37B_Base_7775_baseline_calibration'
DEFAULT_MASS61 = Path('E:/Project/PanxDissertation/AeroCtrlStruc_ch4_static/output/MA37B_Ch4_Static_Aeroelastic/step5_doe_7d/ch4_morph61_5group_mass.json')
LEGACY_CSV = AERO / 'MA37B_Morph_DOE_61/results_analysis/morph_doe_61_mass_inertia.csv'
LEGACY_XB = PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json'
LEGACY_KNEE_MASS = AERO / 'MA37B_Base_Knee_Validation/Zero/structure/results_analysis/mass_properties.json'
DEFAULT_MATLAB = Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe')
OLD_THICKNESS = np.array([6., 5., 14., 4.])
GROUPS = {'wi': (6, 10), 'wo': (4, 8), 'tail': (5, 9), 'wr': (13000009, 13000010)}
ROTATION = np.diag([-1., 1., -1.])
TERMS = ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tensor(components, products=False):
    a, b, c, d, e, f = np.asarray(components, float)
    sign = -1 if products else 1
    return np.array([[a, sign*d, sign*e], [sign*d, b, sign*f], [sign*e, sign*f, c]])


def parallel_axis(position):
    position = np.asarray(position, float)
    return np.dot(position, position)*np.eye(3) - np.outer(position, position)


def state(mass, cg, inertia):
    cg, inertia = np.asarray(cg, float), np.asarray(inertia, float)
    if not np.isfinite(np.r_[mass, cg, inertia.ravel()]).all() or mass <= 0 or cg.shape != (3,) or inertia.shape != (3, 3):
        raise ValueError('质量、质心或惯量无效')
    if not np.allclose(inertia, inertia.T, rtol=0, atol=1e-8) or np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError('惯量张量必须对称正定')
    return dict(mass_kg=float(mass), cg_basic_m=cg.tolist(), inertia_frd_kg_m2=inertia.tolist())


def synthesize_groups(groups, thickness):
    """线性缩放五组原点惯量，再精确移至合成质心并转 FRD。"""
    scales = dict(zip(GROUPS, np.asarray(thickness, float)/OLD_THICKNESS), fixed=1.)
    if set(groups) != set(scales) or not np.isfinite(list(scales.values())).all() or min(scales.values()) <= 0:
        raise ValueError('需要 fixed/wi/wo/tail/wr 五组和四个正有限厚度')
    mass = sum(scales[k]*g['mass_kg'] for k, g in groups.items())
    cg = sum(scales[k]*g['mass_kg']*np.asarray(g['cg_basic_m']) for k, g in groups.items())/mass
    origin = sum(scales[k]*np.asarray(g['I_origin_basic_kg_m2']) for k, g in groups.items())
    inertia = ROTATION @ (origin-mass*parallel_axis(cg)) @ ROTATION
    return state(mass, cg, inertia)


def combine_mass(bare, x_ns, mass_ns=4000.):
    """在 BASIC [x_ns,0,0] 添加点质量，包含三维 Steiner 交叉项。"""
    mass, cg = bare['mass_kg'], np.asarray(bare['cg_basic_m'])
    point = np.array([x_ns, 0., 0.]); total = mass+mass_ns
    center = (mass*cg+mass_ns*point)/total
    inertia = np.asarray(bare['inertia_frd_kg_m2']) + ROTATION @ (
        mass*parallel_axis(cg-center)+mass_ns*parallel_axis(point-center)) @ ROTATION
    return state(total, center, inertia)


def compare_states(actual, expected, mass_tol, cg_tol, inertia_tol):
    for value in (actual, expected):
        state(value['mass_kg'], value['cg_basic_m'], value['inertia_frd_kg_m2'])
    errors = dict(mass_kg=abs(actual['mass_kg']-expected['mass_kg']),
                  cg_m=float(np.max(np.abs(np.asarray(actual['cg_basic_m'])-expected['cg_basic_m']))),
                  inertia_relative=float(np.linalg.norm(np.asarray(actual['inertia_frd_kg_m2'])-expected['inertia_frd_kg_m2']) /
                                         np.linalg.norm(expected['inertia_frd_kg_m2'])))
    if errors['mass_kg'] >= mass_tol or errors['cg_m'] >= cg_tol or errors['inertia_relative'] >= inertia_tol:
        raise ValueError(f'质量属性核对失败：{errors}')
    return errors


def native_mass_state(path):
    raw = read_json(path)
    return state(raw['mass_kg'], raw['cg_m'],
                 ROTATION @ tensor(raw['inertia_cg_components_kg_m2'], products=True) @ ROTATION)


def row_state(row, prefix='bare'):
    return state(float(row[f'{prefix}_mass_kg']), [float(row[f'{prefix}_cg_basic_{a}_m']) for a in 'xyz'],
                 tensor([float(row[f'{prefix}_I{t}_frd_kg_m2']) for t in TERMS]))


def fill_row(row, value, prefix):
    row[f'{prefix}_mass_kg'] = value['mass_kg']
    for axis, v in zip('xyz', value['cg_basic_m']):
        row[f'{prefix}_cg_basic_{axis}_m'] = v
    matrix = np.asarray(value['inertia_frd_kg_m2'])
    for term, (i, j) in zip(TERMS, ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
        row[f'{prefix}_I{term}_frd_kg_m2'] = float(matrix[i,j])


def rescale_bdf(job):
    """只读 BDF，在内存交叉引用后按 check_model 的 mass_properties 口径计算。"""
    from pyNastran.bdf.bdf import read_bdf
    from pyNastran.bdf.mesh_utils.mass_properties import mass_properties
    index, bdf, thickness = job
    bdf = Path(bdf)
    model = read_bdf(str(bdf), xref=False, validate=False, debug=False)
    model.cross_reference()
    def measure():
        mass, cg, components = mass_properties(model)
        return state(mass, cg, ROTATION @ tensor(components, products=True) @ ROTATION)
    expected = native_mass_state(bdf.parent/'results_analysis/mass_properties.json')
    error = compare_states(measure(), expected, 1e-6, 1e-7, 1e-6)
    for ids, old, new in zip(GROUPS.values(), OLD_THICKNESS, thickness):
        for pid in ids:
            prop = model.properties[pid]
            if prop.type != 'PSHELL' or abs(prop.t-old/1000) >= 1e-12 or prop.nsm != 0:
                raise ValueError(f'PID {pid} 不是期望的零 NSM 历史 PSHELL')
            prop.t = float(new)/1000
    result = measure()
    result.update(id=index, legacy_verification=error, source_bdf=str(bdf),
                  source_size=bdf.stat().st_size, source_mtime_ns=bdf.stat().st_mtime_ns)
    return result


def body_jobs(thickness):
    root = AERO/'MA37B_DOE_Base_New'
    jobs = [(j, root/f'MA37B_DOE_Base_New_{j}/structure/structure.bdf', thickness) for j in range(61)]
    jobs.append((61, AERO/'MA37B_Base_Knee_Validation/Zero/structure/structure.bdf', thickness))
    return jobs


def prepare_body_mass(out, thickness, workers=6, force=False):
    csv_path, knee_path = out/'base_doe_61_mass_7775.csv', out/'knee_bare_mass_7775.json'
    jobs = body_jobs(thickness)
    if not force and csv_path.is_file() and knee_path.is_file():
        rows, knee = read_csv(csv_path), read_json(knee_path)
        all_rows = rows+[knee]
        valid = len(rows)==61 and knee.get('baseline_thickness_mm')==list(thickness) and knee.get('legacy_verified_count')==62
        for row, (index, bdf, _) in zip(all_rows, jobs):
            valid = valid and int(row['id'])==index and int(row['source_size'])==bdf.stat().st_size and int(row['source_mtime_ns'])==bdf.stat().st_mtime_ns
        if valid:
            for row in rows:
                row_state(row)
            state(knee['mass_kg'], knee['cg_basic_m'], knee['inertia_frd_kg_m2'])
            return rows, knee
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(rescale_bdf, jobs))
    rows = []
    for value in values[:61]:
        row = dict(id=value['id']); fill_row(row, value, 'bare')
        row.update({k:value[k] for k in ('source_bdf','source_size','source_mtime_ns')}); rows.append(row)
    knee = values[-1]; knee['baseline_thickness_mm'] = list(thickness)
    knee['legacy_verified_count'] = len(values)
    knee['cg_m'] = knee['cg_basic_m']
    basic = ROTATION @ np.asarray(knee['inertia_frd_kg_m2']) @ ROTATION
    knee['inertia_cg_components_kg_m2'] = [float(basic[0,0]),float(basic[1,1]),float(basic[2,2]),
                                         -float(basic[0,1]),-float(basic[0,2]),-float(basic[1,2])]
    write_csv(csv_path, rows); write_json(knee_path, knee)
    return rows, knee


def prepare_morph_mass(mass61, thickness, knee, legacy_rows, x_ns):
    records = mass61['records']
    if len(records)!=61 or {int(k) for k in records} != set(range(61)) or len(legacy_rows)!=61:
        raise ValueError('变构质量输入必须为 0..60 共61行')
    rows, errors = [], []
    native_knee = native_mass_state(LEGACY_KNEE_MASS)
    for j, old in enumerate(legacy_rows):
        rec = records[str(j)]
        if int(old['id'])!=j or rec['id']!=j or rec['case']!=old['case'] or not np.allclose(rec['x_m'], [float(old[k]) for k in ('m_wing_SF_deg','m_wing_HL_mm','tail_deg')], rtol=0, atol=1e-9):
            raise ValueError('变构样本身份或坐标错位')
        original = synthesize_groups(rec['groups'], OLD_THICKNESS)
        try:
            errors.append(compare_states(original, row_state(old), 1e-7, 1e-8, 1e-3))
        except ValueError as error:
            raise ValueError(f"{rec['case']} 原厚度核对失败：{error}") from error
        bare = synthesize_groups(rec['groups'], thickness)
        if j==0:
            native_error = compare_states(original, native_knee, 1e-6, 1e-7, 1e-6)
            new_error = compare_states(bare, knee, 1e-5, 1e-7, 1e-6)
            ixx_diff = float(old['bare_Ixx_frd_kg_m2'])-original['inertia_frd_kg_m2'][0][0]
            ixx_relative_diff = ixx_diff/original['inertia_frd_kg_m2'][0][0]
        row = dict(old); fill_row(row, bare, 'bare'); fill_row(row, combine_mass(bare, x_ns), 'combined'); rows.append(row)
    if np.ptp([row['bare_mass_kg'] for row in rows]) >= 1e-7:
        raise ValueError('61构型裸质量不守恒')
    audit = dict(inertia_definition='CENTROID_LUMPED_PYNASTRAN_MASS_PROPERTIES',
                 legacy_csv_inertia_relative_diff=dict(min=min(e['inertia_relative'] for e in errors),
                                                       max=max(e['inertia_relative'] for e in errors),
                                                       M00_ref=errors[0]['inertia_relative']),
                 m00_Ixx_diff_kg_m2=ixx_diff, m00_Ixx_relative_diff=ixx_relative_diff,
                 legacy_csv_mass_error_max_kg=max(e['mass_kg'] for e in errors),
                 legacy_csv_cg_error_max_m=max(e['cg_m'] for e in errors),
                 m00_legacy_native_check=native_error, m00_new_native_check=new_error,
                 legacy_native_mass_json=str(LEGACY_KNEE_MASS),
                 bare_mass_spread_kg=float(np.ptp([row['bare_mass_kg'] for row in rows])))
    return rows, audit


def run_matlab(matlab, output, thickness):
    quote = lambda value: "'"+str(value).replace("'", "''")+"'"
    expression = (f"addpath({quote((PROJECT/'matlab/morph_coopt').as_posix())}); "
                  f"morph_ch3_7775_base_calibration(struct('output_dir',{quote(output.as_posix())},"
                  f"'baseline_thickness_mm',[{' '.join(format(t,'.17g') for t in thickness)}]));")
    subprocess.run([str(matlab), '-batch', expression], check=True)


def finalize(out, rows, knee, summary):
    if summary['status']!='CALIBRATED' or not 6.839 <= summary['x_ns_m'] <= 11.5:
        raise ValueError('校准尚未找到通过全部判据的采用点')
    for row in rows:
        fill_row(row, combine_mass(row_state(row), summary['x_ns_m']), 'combined')
    write_csv(out/'morph_doe_61_mass_inertia_7775.csv', rows)
    xb = read_json(LEGACY_XB)
    thickness = knee['baseline_thickness_mm']
    xb.update(status='ADOPTED_CALIBRATED_BASELINE', baseline_thickness_mm=thickness,
              x_s0_reference='UniformLiftingSurface_'+'_'.join(f'{v:g}' for v in thickness)+'_mm',
              legacy_x_b_star_reference=str(LEGACY_XB), calibration_rule=summary['calibration_rule'],
              x_ns_m=summary['x_ns_m'], mass_struct_kg=knee['mass_kg'], mass_ns_kg=4000.,
              total_mass_kg=knee['mass_kg']+4000., structure=str(out/'knee_bare_mass_7775.json'),
              reference_ld_mat=str(out/'base_7775_calibration_results.mat'))
    write_json(out/'x_b_star_7775.json', xb)
    return xb


def write_report(out, knee, summary=None, mass61_json=DEFAULT_MASS61, mass_audit=None):
    mass = knee['mass_kg']; thickness = knee['baseline_thickness_mm']
    if summary and summary['status']=='CALIBRATED':
        opening = (f"固定 Knee 外形在新翼面厚度 {thickness} mm 下采用 "
                   f"$x_{{\\mathrm{{ns}}}}^{{R*}}={summary['x_ns_m']:.3f}\\ \\mathrm{{m}}$，"
                   f"其五工况 $K_A={summary['adopted']['K_A']:.6f}$、"
                   f"$\\max\\lvert\\delta_e\\rvert={summary['adopted']['peak_de_deg']:.4f}^\\circ$。"
                   '采用点来自原生 Fluent 气动与精确结构质量下通过静态、采样域和严格飞行品质约束的 Pareto Knee。')
    else:
        opening = f'新翼面厚度 {thickness} mm 的质量输入已准备，裸结构质量为 {mass:.6f} kg。站位校准将在 MATLAB 入口执行后登记。'
    text = ['# 第三章新翼面基准校准', '', opening, '',
            f'固定机身外形沿用 `MA37B_Base_Knee`；共同非结构质量为 4000 kg，全机质量为 {mass+4000:.6f} kg。', '',
            '质量合成采用五分组原点惯量线性缩放与三维 Steiner 平移；气动力矩先转到新裸质心，再转到合成质心。', '',
            '4D 自洽比较沿用原 87 个 Universal Kriging 模型定义及五种子搜索。原生站位筛选采用无动力冻结点 BTT 双通道模型；五状态来源沿用单线性舵效模型，负侧未实测标志单独保留。', '']
    if mass_audit:
        difference = mass_audit['legacy_csv_inertia_relative_diff']
        text.extend([
            '统一采用与第3.2节及第4章一致的质心集总惯量，原厚度 `M00_ref` 与原生 Knee 质量文件的惯量相对误差为 '
            f"${mass_audit['m00_legacy_native_check']['inertia_relative']:.3e}$，新厚度与直接改厚 Knee 的相对误差为 "
            f"${mass_audit['m00_new_native_check']['inertia_relative']:.3e}$。"
            '历史变构 CSV 采用单元内分布式二阶矩积分，其与集总定义的 Frobenius 相对差为 '
            f"$[{100*difference['min']:.3f}, {100*difference['max']:.3f}]\\%$，`M00_ref` 的 $I_{{xx}}$ 差为 "
            f"${mass_audit['m00_Ixx_diff_kg_m2']:+.6f}\\ \\mathrm{{kg\\,m^2}}$"
            f"（${100*mass_audit['m00_Ixx_relative_diff']:+.3f}\\%$）；精确数值保存在 `analysis_summary.json`。", ''])
    if summary and summary['status']=='CALIBRATED':
        locked = read_json(LEGACY_XB)['parameters_mm']
        text.extend([
            f'锁定外形为 $x_g^*=[{locked[0]:.6f}, {locked[1]:.6f}, {locked[2]:.6f}]\\ \\mathrm{{mm}}$；下表按每个代表点相同的非结构质量站位比较锁定外形。', '',
            '| 4D 代表点 | $L_{\\mathrm{head}}$ (mm) | $H_{\\mathrm{body}}$ (mm) | $W_{\\mathrm{body}}$ (mm) | $x_{\\mathrm{ns}}$ (m) | $K_A$ | $\\max\\lvert\\delta_e\\rvert$ ($^\\circ$) | 锁定外形 $K_A$ | 锁定外形 $\\max\\lvert\\delta_e\\rvert$ ($^\\circ$) | $\\Delta K_A$ | 几何位移 (mm) |',
            '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for row in summary['representatives_4d']:
            text.append(f"| `{row['name']}` | {row['Lhead_mm']:.6f} | {row['Hbody_mm']:.6f} | {row['Wbody_mm']:.6f} | "
                        f"{row['x_ns_m']:.6f} | {row['K_A']:.6f} | {row['peak_de_deg']:.6f} | {row['locked_K_A_same_xns']:.6f} | "
                        f"{row['locked_peak_de_same_xns']:.6f} | {row['delta_K_A']:+.6f} | {row['geometry_shift_mm']:.6f} |")
        text.extend(['', '原生固定 Knee 的站位对照采用同一新结构质量、气动来源与归一化分母：', '',
                     '| 原生站位 | $x_{\\mathrm{ns}}$ (m) | $K_A$ | $\\max\\lvert\\delta_e\\rvert$ ($^\\circ$) | 静态通过 | $15^\\circ$ 采样域 | R1 通过 |',
                     '| :--- | ---: | ---: | ---: | :---: | :---: | :---: |'])
        for label, key in (('历史采用站位','legacy_station'), ('精确等质心站位','equal_CG_station'),
                           ('4D Knee 同站位','native_at_4d_knee_xns'), ('最终采用站位','adopted')):
            row = summary[key]
            flags = ['是' if row[k] else '否' for k in ('static_pass','within_sample_domain','R1_pass')]
            if not row['controller_checked']:
                flags[2] = '未检查'
            text.append(f"| {label} | {row['x_ns_m']:.6f} | {row['K_A']:.6f} | {row['peak_de_deg']:.6f} | {' | '.join(flags)} |")
        text.append('')
    if summary:
        text.extend([f"站位选择规则：{summary['calibration_rule']}。", '',
                     '完整站位、约束和控制指标见 `base_7775_xns_scan.csv`；4D 代表点与原生 Knee、等质心站位指标见 `base_7775_calibration_summary.json`。', ''])
    (out/'base_7775_calibration_report.md').write_text('\n'.join(text), encoding='utf-8')
    task_root = out.parent
    (task_root/'任务说明.txt').write_text(
        f'采用任务：第三章7/7/7/5基准校准；厚度{thickness}mm；状态：'+('校准完成' if summary and summary['status']=='CALIBRATED' else '质量输入准备完成')+'。\n'
        f'裸质量：{mass:.9f}kg；非结构质量：4000kg；全机质量：{mass+4000:.9f}kg。\n'
        + (f"采用站位：{summary['x_ns_m']:.6f}m。\n" if summary and summary['status']=='CALIBRATED' else '采用站位：待MATLAB校准；当前combined列为准备值。\n') +
        f'入口：DOE_Calcu_process/run_ma37b_ch3_7775_baseline_calibration.py；报告：{out}/base_7775_calibration_report.md。\n'
        f'结构来源：{AERO}/MA37B_DOE_Base_New/MA37B_DOE_Base_New_0..60/structure/structure.bdf及{AERO}/MA37B_Base_Knee_Validation/Zero/structure/structure.bdf；只读内存改厚。\n'
        f'变构质量来源：{mass61_json}；历史列模式及复现核对：{LEGACY_CSV}；采用关系来源：{LEGACY_XB}。\n'
        '气动来源：project_config_base_fixed_4d_kriging_optimization.json指定融合工作簿用于4D搜索，旧采用JSON指定Knee Fluent用于固定外形站位筛选。\n'
        '顺序：质量核对与合成→MATLAB 4D比较及站位校准→采用JSON及合成惯量更新。网格与求解容差继承来源，未启动原生求解。\n'
        'results_analysis：本次质量输入与报告；MATLAB执行后的校准产物以文件说明为准。其他已有一级子目录本次未参与。\n', encoding='utf-8')
    notes = [
        'base_doe_61_mass_7775.csv：61机身裸质量kg、BASIC质心m、FRD惯量kg m2及缓存来源。',
        'knee_bare_mass_7775.json：固定Knee新裸质量及原厚度核对结果。',
        'morph_doe_61_mass_inertia_7775.csv：61变构裸/合成质量、质心与FRD惯量，列名同历史CSV；校准前combined列为准备值。',
        'base_7775_calibration_report.md：本次结论与方法。',
        'analysis_summary.json：本次执行状态与失败原因。',
    ]
    if summary:
        notes.extend([
            'base_7775_4d_representatives.csv：四类4D代表点、同站位锁定外形对照及几何距离。',
            'base_7775_xns_scan.csv：逐站位静态、采样域、控制与严格飞行品质指标；未检查控制项为空。',
            'base_7775_calibration_summary.json / base_7775_calibration_results.mat：站位选择、参考升阻比分母和完整校准数据。',
            'x_b_star_7775.json：本次校准通过的新采用点及来源。',
        ])
    (out/'文件说明.txt').write_text('\n'.join(notes)+'\n', encoding='utf-8')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT, help='父级任务目录；默认 output/MA37B_Base_7775_baseline_calibration。')
    p.add_argument('--thickness-mm', nargs=4, type=float, default=[7.,7.,7.,5.], metavar=('WI','WO','TAIL','WR'), help='四组正有限厚度mm，顺序为内翼、外翼、尾翼、主翼内部梁/肋腹板，默认7 7 7 5。')
    p.add_argument('--mass61-json', type=Path, default=DEFAULT_MASS61, help='五分组变构质量JSON。')
    p.add_argument('--workers', type=int, default=6, help='BDF只读质量处理进程数，正整数，默认6。')
    p.add_argument('--matlab', type=Path, default=DEFAULT_MATLAB, help='MATLAB可执行文件，仅 --run-matlab 生效。')
    p.add_argument('--run-matlab', action='store_true', help='质量准备后执行正式4D自洽搜索和站位校准。')
    p.add_argument('--force-mass', action='store_true', help='重新计算61机身及Knee质量缓存。')
    p.add_argument('--no-report', action='store_true', help='跳过Markdown与两个说明TXT生成。')
    return p


def main(argv=None):
    parser = build_parser(); args = parser.parse_args(argv)
    if args.workers<1 or not np.isfinite(args.thickness_mm).all() or min(args.thickness_mm)<=0:
        parser.error('workers必须为正整数，厚度必须为四个正有限值')
    resolve = lambda path: (path if path.is_absolute() else PROJECT/path).resolve()
    out = resolve(args.output_dir)/'results_analysis'; out.mkdir(parents=True, exist_ok=True)
    try:
        _, knee = prepare_body_mass(out, args.thickness_mm, args.workers, args.force_mass)
        legacy = read_csv(LEGACY_CSV)
        rows, mass_audit = prepare_morph_mass(read_json(resolve(args.mass61_json)), args.thickness_mm, knee, legacy, read_json(LEGACY_XB)['x_ns_m'])
        write_csv(out/'morph_doe_61_mass_inertia_7775.csv', rows, list(legacy[0]))
        summary = None
        if args.run_matlab:
            run_matlab(resolve(args.matlab), out, args.thickness_mm)
            summary = read_json(out/'base_7775_calibration_summary.json')
            finalize(out, rows, knee, summary)
        if not args.no_report:
            write_report(out, knee, summary, resolve(args.mass61_json), mass_audit)
    except Exception as error:
        write_json(out/'analysis_summary.json', dict(status='FAILED', reason=str(error), external_solver_calls=0))
        if not args.no_report:
            (out.parent/'任务说明.txt').write_text(
                f'任务：第三章新翼面基准校准；厚度{args.thickness_mm}mm；状态：失败。\n入口：DOE_Calcu_process/run_ma37b_ch3_7775_baseline_calibration.py。\n'
                f'原因：{error}\n状态摘要：{out}/analysis_summary.json；既有采用点本次未更新。\n', encoding='utf-8')
            (out/'文件说明.txt').write_text('analysis_summary.json：本次失败原因。\n已有数值文件以各自校准摘要为准，本次未生成新的采用结果。\n', encoding='utf-8')
        raise
    status = dict(status='CALIBRATED' if summary else 'MASS_PREPARED', output_dir=str(out),
                  mass61_json=str(resolve(args.mass61_json)), baseline_thickness_mm=args.thickness_mm,
                  mass_audit=mass_audit, external_solver_calls=0)
    write_json(out/'analysis_summary.json', status)
    print(json.dumps(status, ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
