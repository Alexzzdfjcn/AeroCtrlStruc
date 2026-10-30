"""One native PK diagnostic of the Ma4 near-zero ASE roots."""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment

from Nastran import ase_ma4_1g_pole_repair as repair
from Nastran import ase_ma4_1g_state as state
from Nastran import ase_ma4_1g_trim as trim_task
from Nastran import ase_single_point_interface as audit
from Nastran import current_flutter as native
from Nastran.ase_single_point_resolution import preserve_snapshot
from Nastran.ase_state_space import system_eigensystem
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.flutter_speed import read_native_basis
from Nastran.runner.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.structure_native import _read_model
from config import ProjectConfig


OUTPUT = 'MA37_internal_plate_Ma4_1g_ase_rigid_root_diagnostic'
LABEL = 'ASE_MA4_1G_RIGID_ROOT_DIAGNOSTIC'
BASELINE = 'MA37_internal_plate_Ma4_1g_ase_root_repair'
SCRATCH = 'D:/SCRATCH/MA37_Ma4_ase_rigid_root_diagnostic'


def settings(config):
    root = config.output_dir_path
    parent = (config.base_dir/'output').resolve()
    repair.require(not root.is_symlink() and root.name == OUTPUT and root.parent.resolve() == parent,
                   '诊断输出必须是指定独立目录。')
    opts = config.ase_ma4_1g_trim
    repair.require(config.unit_system == 'SI' and opts.get('normal_modes') == 50
        and opts.get('target_upward_load_factor') == 1.
        and opts.get('source_result_dir') == 'output/MA37_internal_plate_revised_Ma4_AoA10'
        and opts.get('source_interface_dir') == 'output/MA37_ase_single_point_ma4_interface_resolution'
        and opts.get('pole_scratch') == SCRATCH, '模型、来源或scratch配置不一致。')
    for key, expected in [('aepress_mach', 4.), ('rho_inf', .01801), ('v_inf', 1207.2228),
                          ('q_inf', 13123.768934), ('sol144_aestol', 1e-8),
                          ('sol144_load_epsilon_limit', 1e-5)]:
        repair.require(math.isclose(float(getattr(config, key)), expected, rel_tol=1e-12), '工况不一致：'+key)
    repair.require([opts.get(k) for k in ('actuator_natural_frequency_hz', 'actuator_damping_ratio',
        'actuator_dc_gain', 'actuator_parameter_status', 'lag_count_candidates')]
        == [20., .7, 1., 'VERIFICATION_ONLY', [6, 8, 10, 12]], '执行机构或拟合设置不一致。')
    expected = ['memory=16gb', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
                'sysfield=scr*(buffio=yes,raw=yes)', 'sdir='+SCRATCH.lower()]
    repair.require([str(arg).lower() for arg in config.nastran_command_args] == expected,
                   'SOL145命令或独立scratch不一致。')
    return root.resolve()


def prepare_native(root, baseline, *, read_only=False):
    """Copy the accepted deck; change only PK EPS and the requested diagnostic."""
    source = baseline/'native_pk_check'
    deck = (source/'main_sol145.bdf').read_text(encoding='ascii')
    repair.require(deck.count('DIAG 50\n') == 1 and 'DIAG 39' not in deck,
                   '原生诊断控制行不唯一。')
    deck = deck.replace('DIAG 50\n', 'DIAG 39,50\n', 1)
    text = (source/'flutter_parameters.bdf').read_text(encoding='ascii')
    lines = text.splitlines(keepends=True)
    positions = [i for i, line in enumerate(lines) if line.startswith('FLUTTER ')]
    repair.require(len(positions) == 1, '原生FLUTTER卡不唯一。')
    pos = positions[0]
    line = lines[pos].rstrip('\r\n')
    repair.require(len(line) == 72 and line[48:56].strip() == 'TCUB'
                   and math.isclose(float(line[64:72]), 1e-5, rel_tol=1e-12),
                   '原生PK、TCUB或EPS字段不一致。')
    lines[pos] = line[:64]+'.0000001'+('\n' if lines[pos].endswith('\n') else '')
    directory = root/'native_pk_check'
    def keep_or_verify(path, contents):
        if read_only:
            repair.require(path.is_file() and path.read_bytes() == contents,
                           '纯后处理输入缺失或与来源不一致：'+str(path))
        else:
            repair._same_or_write(path, contents)
    for name in ('structure.bdf', 'aero_flutter.bdf'):
        keep_or_verify(root/name, (baseline/name).read_bytes())
    keep_or_verify(directory/'main_sol145.bdf', deck.encode('ascii'))
    keep_or_verify(directory/'flutter_parameters.bdf', ''.join(lines).encode('ascii'))
    original = _read_model(source/'flutter_parameters.bdf')
    written = _read_model(directory/'flutter_parameters.bdf')
    old_k = sorted({float(k) for card in original.mkaeros for k in card.reduced_freqs})
    new_k = sorted({float(k) for card in written.mkaeros for k in card.reduced_freqs})
    repair.require(old_k == new_k and len(new_k) == 44
        and math.isclose(written.flutters[25001].epsilon, 1e-7, rel_tol=1e-12),
        '诊断EPS或原始约化频率表回读不一致。')
    return directory


def run_once(directory, config, *, run_requested):
    attempt = directory/'solver_attempt.json'
    if attempt.exists():
        previous = json.loads(attempt.read_text(encoding='utf-8'))
        if previous.get('status') == 'STARTED' and (directory/'.main_sol145.run.lock').exists():
            return dict(status='RUNNING', solver_calls=0, solver_calls_total=1)
        repair.require(previous.get('status') == 'COMPLETE',
                       '唯一原生诊断已失败或中断，不自动重试：'+str(previous.get('error', previous.get('status'))))
        native.completed(directory, 'main_sol145', zona=True)
        return dict(status='PASS', solver_calls=0, solver_calls_total=1)
    repair.require(run_requested, '缺少本诊断的原生SOL145结果；纯后处理不会补算。')
    outputs = [directory/('main_sol145'+suffix) for suffix in ('.f04', '.f06', '.log', '.op2')]
    outputs += [directory/'native_basis.op4', directory/'native_pk_vectors.op4']
    repair.require(not any(path.exists() for path in outputs), '存在未登记的原生输出；保留文件并停止。')
    repair.capability_check(config.base_dir)
    repair.scratch_check(config.ase_ma4_1g_trim['pole_scratch'])
    attempt.write_text(json.dumps(dict(status='STARTED', solution=145, eps=1e-7), indent=2), encoding='utf-8')
    try:
        run = run_nastran(directory, config, bdf_filename='main_sol145.bdf')
        native.completed(directory, 'main_sol145', run, zona=True)
        attempt.write_text(json.dumps(dict(status='COMPLETE', solution=145, eps=1e-7), indent=2), encoding='utf-8')
        return dict(status='PASS', solver_calls=1, solver_calls_total=1)
    except Exception as exc:
        attempt.write_text(json.dumps(dict(status='FAIL', solution=145, eps=1e-7, error=str(exc)),
                                      ensure_ascii=False, indent=2), encoding='utf-8')
        return dict(status='FAIL', solver_calls=1, solver_calls_total=1, error=str(exc))


def stiffness_audit(source_modes, solver_modes, stiffness):
    repair.require(list(source_modes) == list(solver_modes) == list(range(1, 51))
        and np.shape(stiffness) == (50, 50) and np.isfinite(stiffness).all(), '模态刚度资料不完整。')
    rows = []
    for mode in range(1, 51):
        a = float(source_modes[mode]['eigenvalue'])
        b = float(solver_modes[mode]['eigenvalue'])
        c = float(stiffness[mode-1, mode-1])
        rows.append(dict(mode=mode, kind='RIGID' if mode <= 6 else 'ELASTIC',
            sol103_eigenvalue_per_s2=a, sol145_eigenvalue_per_s2=b, native_khh_per_s2=c,
            sign_difference_sol145_khh=bool(np.sign(b) != np.sign(c)),
            absolute_difference_per_s2=abs(b-c),
            status=('SIGN_DIFFERENCE_UNEXPLAINED' if np.sign(b) != np.sign(c)
                    else 'SIGN_AGREES')))
    return rows


def near_root_comparison(old, new):
    def expand(roots):
        return [r for r in repair._root_rows(roots)
                if abs(complex(r['eigenvalue_real_per_s'], r['eigenvalue_imag_per_s'])) <= 1e-3]
    before, after = expand(old), expand(new)
    if not before or not after:
        return [], dict(status='UNRESOLVED', old_count=len(before), new_count=len(after))
    x = np.array([complex(r['eigenvalue_real_per_s'], r['eigenvalue_imag_per_s']) for r in before])
    y = np.array([complex(r['eigenvalue_real_per_s'], r['eigenvalue_imag_per_s']) for r in after])
    ii, jj = linear_sum_assignment(abs(x[:, None]-y[None, :]))
    rows = [dict(old_branch=before[i]['branch'], old_type=before[i]['root_type'],
        old_real_per_s=float(x[i].real), old_imag_per_s=float(x[i].imag),
        new_branch=after[j]['branch'], new_type=after[j]['root_type'],
        new_real_per_s=float(y[j].real), new_imag_per_s=float(y[j].imag),
        distance_per_s=float(abs(x[i]-y[j])), identity='NEAREST_VALUE_ONLY_NOT_BRANCH_IDENTITY')
        for i, j in zip(ii, jj)]
    return rows, dict(status='DIAGNOSTIC_ONLY', old_count=len(before), new_count=len(after),
                      paired_count=len(rows), maximum_distance_per_s=max(r['distance_per_s'] for r in rows))


def rigid_static_singular_values(data):
    q0, _ = repair.low_frequency_constraints(data['k'], data['native_Q'][:, :, :50])
    matrix = data['stiffness']-float(data['dynamic_pressure_pa'])*q0
    elastic = matrix[6:, 6:]
    repair.require(np.isfinite(matrix).all() and np.linalg.cond(elastic) < 1e12,
                   '弹性静态分块不适合消元，刚体有效静刚度未计算。')
    reduced = matrix[:6, :6]-matrix[:6, 6:]@linalg.solve(elastic, matrix[6:, :6])
    return [float(v) for v in linalg.svdvals(reduced)]


def rigid_stiffness_variants(data, modes):
    mass, stiffness = data['mass'], data['stiffness']
    q, tau = float(data['dynamic_pressure_pa']), float(data['tau_s'])
    q0, slope = repair.low_frequency_constraints(data['k'], data['native_Q'][:, :, :50])
    zero, identity = np.zeros_like(mass), np.eye(len(mass))
    right = linalg.block_diag(identity, mass)
    rows = []
    for name in ('NATIVE_KHH', 'SIGNED_MODAL_VALUES', 'ZERO_RIGID_BLOCK'):
        trial = stiffness.copy()
        if name == 'SIGNED_MODAL_VALUES':
            for i in range(6):
                trial[i, i] = abs(trial[i, i])*np.sign(modes[i+1]['eigenvalue'])
        elif name == 'ZERO_RIGID_BLOCK':
            trial[:6, :6] = 0.
        left = np.block([[zero, identity], [-(trial-q*q0), q*tau*slope]])
        values = linalg.eigvals(left, right)
        for value in sorted((x for x in values if abs(x) <= 1e-3), key=lambda x: (x.real, x.imag)):
            rows.append(dict(variant=name, real_per_s=float(value.real), imag_per_s=float(value.imag),
                             use='IN_MEMORY_DIAGNOSTIC_ONLY'))
    return rows


def iteration_evidence(path):
    pattern = re.compile(r'ESTIMATED REDUCED FREQUENCY \(K\)\s+([+\-0-9.E]+)', re.I)
    frequencies, examples, zero_rows = [], [], []
    in_zero = False
    trace_started = False
    with Path(path).open(encoding='utf-8', errors='replace') as stream:
        for index, line in enumerate(stream, 1):
            if 'TRACE FOR PK METHOD LOOP' in line:
                trace_started = True
                examples.append(f'{index}: {line.rstrip()}')
            if trace_started and (match := pattern.search(line)):
                frequency = float(match.group(1))
                frequencies.append(frequency)
                if len(examples) < 160:
                    examples.append(f'{index}: {line.rstrip()}')
                in_zero = len(frequencies) == 1 and frequency == 0.
                continue
            if in_zero:
                tokens = line.split()
                if len(tokens) == 5:
                    try:
                        real, imag, reduced, freq, damping = map(float, tokens)
                    except ValueError:
                        continue
                    zero_rows.append(dict(real_per_s=real, imag_per_s=imag, reduced_frequency=reduced,
                                          frequency_hz=freq, damping=damping))
                    if len(zero_rows) == 100:
                        in_zero = False
    return dict(status='PRESENT' if frequencies and len(zero_rows) == 100 else 'UNRESOLVED',
                estimated_frequency_count=len(frequencies), first_estimated_k=frequencies[0] if frequencies else None,
                zero_trace_root_count=len(zero_rows),
                zero_trace_near_real_count=sum(abs(complex(r['real_per_s'], r['imag_per_s'])) <= 1e-3
                                               and r['imag_per_s'] == 0. for r in zero_rows)), examples, zero_rows


def trace_operator_comparison(trace, operator):
    zero = [r for r in trace if abs(complex(r['real_per_s'], r['imag_per_s'])) <= 1e-3]
    if not zero or not operator:
        return []
    x = np.array([complex(r['real_per_s'], r['imag_per_s']) for r in zero])
    y = np.array([complex(r['operator_real'], r['operator_imag']) for r in operator])
    ii, jj = linear_sum_assignment(abs(x[:, None]-y[None, :]))
    return [dict(native_trace_real_per_s=float(x[i].real), native_trace_imag_per_s=float(x[i].imag),
        offline_operator_real_per_s=float(y[j].real), offline_operator_imag_per_s=float(y[j].imag),
        distance_per_s=float(abs(x[i]-y[j])), identity='NEAREST_VALUE_ONLY_NOT_BRANCH_IDENTITY')
        for i, j in zip(ii, jj)]


def write_outputs(root, summary, iterations=()):
    root = Path(root).resolve()
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
        default=audit.json_value), encoding='utf-8')
    if iterations:
        (analysis/'pk_iteration_excerpt.txt').write_text('\n'.join(iterations)+'\n', encoding='utf-8')
    detail = summary.get('near_native_comparison', {})
    error_text = (summary.get('error') or ('尚未完成' if summary['status'] in ('PREPARING', 'PREPARED_NOT_RUN', 'RUNNING_NATIVE') else '无')).rstrip('。')
    near_roots = summary.get('near_zero_native_roots', [])
    root_text = '；'.join(f'{r["branch"]}: {r["real_per_s"]:.8g} {r["imag_per_s"]:+.8g}i'
                          for r in near_roots) or '未完成'
    sensitivity = summary.get('low_frequency_diagnostic', {}).get('rigid_stiffness_sensitivity', {})
    sensitivity_text = (f'原矩阵实根／复根为 {sensitivity.get("original_near_real_count")}／'
        f'{sensitivity.get("original_near_complex_count")}；内存中零化刚体残余刚度后为 '
        f'{sensitivity.get("trial_near_real_count")}／{sensitivity.get("trial_near_complex_count")}。'
        if sensitivity else '未完成。')
    variants = summary.get('rigid_stiffness_variant_counts', {})
    signed = variants.get('SIGNED_MODAL_VALUES', {})
    growth = summary.get('matched_native_positive_roots', [])
    growth_text = '；'.join(f'POINT {r["branch"]}: {r["real_per_s"]:.8g} {r["imag_per_s"]:+.8g}i s⁻¹'
                            for r in growth) or '无或未完成'
    trace = summary.get('iteration', {})
    trace_text = (f'DIAG 39零频原生特征值表共{trace["zero_trace_root_count"]}根，其中近零实根'
        f'{trace["zero_trace_near_real_count"]}条。该表在最终汇总前已按实根记录，排除本项目后处理将这些复根改成实根；'
        '求解器更早的内部处理仍未确认。' if trace.get('status') == 'PRESENT' else 'DIAG 39零频特征值表尚未完成核查。')
    comparison_text = ('EPS从1e-5收紧至1e-7后，七条近零实根在F06打印精度内不变。'
        if detail.get('old_count') == detail.get('new_count') == 7 and detail.get('maximum_distance_per_s') == 0.
        else 'EPS单点对照结果见近零根比较表；资料不足时不推断差异原因。')
    singular = summary.get('rigid_static_singular_values')
    singular_text = ', '.join(f'{v:.6g}' for v in singular) if singular else '未完成'
    abs_error = summary.get('khh_absolute_eigenvalue_max_relative_difference')
    abs_error_text = f'{abs_error:.6g}' if abs_error is not None else '未完成'
    exported = summary.get('native_export')
    real_vector_text = (f'- 原生汇总实根的振型列数／独立秩：{exported["summary_real_vector_count"]}／'
        f'{exported["summary_real_vector_rank"]}；另列实根未提供原生振型。'
        if exported else '- 原生实根振型尚未完成核查。')
    missing_text = ('现有结果未导出FA1实际使用的零频有效刚度和阻尼矩阵，也没有全部附加实根的原生振型，'
        '因此不能在两种算子或特征值求解的内部处理之间确定唯一原因。'
        if exported else '原生和状态空间资料尚未完成核查，不能判定根型差异的原因。')
    structure_text = ('现有结构六维刚体空间检查通过，但不能仅凭这一点证明所有结构细节准确；'
        '实根／复根差异未获得原生证据时保留UNRESOLVED。'
        if exported else '原生结构及根型核查尚未完成，不能据此判断是否需要调整结构。')
    report = [
        '# Ma4／30 km 单点 ASE 近零根诊断', '',
        f'任务状态：**{summary["status"]}**；状态空间验证：**{summary["ASE_STATE_SPACE_VALIDATED"]}**。',
        f'本次求解器调用：{summary.get("solver_calls", 0)}；本目录累计：{summary.get("solver_calls_total", 0)}。', '',
        '## 工况与方法', '',
        '沿用23,489.480352 kg带蒙皮结构、六阶刚体和44阶弹性MASS模态、7296个气动box；Ma4、30 km、'
        'ρ=0.01801 kg/m³、V=1207.2228 m/s、q=13123.768934 Pa。结构、连接及气动离散未变。',
        '与原EPS=1e-5的同工况原生算例比较，本诊断仅把PK EPS调为1e-7并开启DIAG 39；'
        '这是一次数值诊断，不代表容差收敛验证。DIAG 39可输出PK迭代信息，见'
        '[MSC气动弹性分析指南](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide.pdf?save_local=true)。', '',
        '## 结果与解释', '',
        f'- 原生完成状态：{summary.get("native_status", "NOT_RUN")}；极点对照：{summary.get("native_pole_status", "NOT_RUN")}。',
        f'- 原生代表根匹配通过／未确认：{summary.get("matched_root_records", "未完成")}／'
        f'{summary.get("unverified_root_records", "未完成")}；拟合、有效质量和实现回收状态分别为 '
        f'{summary.get("quality", {}).get("rfa_fit_status", "NOT_RUN")}／'
        f'{summary.get("quality", {}).get("effective_mass_status", "NOT_RUN")}／'
        f'{summary.get("quality", {}).get("realization_closure_status", "NOT_RUN")}。',
        f'- 原生近零极点数量（旧／新）：{detail.get("old_count", "未完成")}／{detail.get("new_count", "未完成")}；'
        '最近数值对应仅用于观察，不构成分支身份确认。',
        f'- 新旧近零根最近数值的最大差：{detail.get("maximum_distance_per_s", "未完成")} s⁻¹；'
        '数值一致时也只说明本次对照在原生打印精度内一致。',
        f'- 新原生近零代表根（s⁻¹）：{root_text}。',
        f'- 已匹配的原生正增长根：{growth_text}。',
        real_vector_text,
        f'- 刚体模态表与原生KHH符号差异：{summary.get("rigid_sign_difference_modes", [])}；'
        '差异已如实记录，不据此改写矩阵。',
        f'- 原生KHH对角与模态表特征值绝对值的最大相对差：'
        f'{abs_error_text}；'
        '这是一项输出对照，不能单独证明求解器内部处理机制。',
        f'- 残余刚度的离线敏感性：{sensitivity_text}这项试验未改变结构，也不作为原生极点等价证明。',
        (f'- 仅在副本将六阶刚体刚度对角改为模态表带符号值时，近零实根／复根为 '
         f'{signed["real"]}／{signed["complex"]}；未复现七条原生实根。' if signed else '- 带符号模态值的敏感性检查尚未完成。'),
        f'- 消去弹性静态坐标后的刚体有效静刚度奇异值（MASS归一化坐标）：{singular_text}。',
        f'- PK迭代信息：{summary.get("iteration_status", "NOT_RUN")}。{trace_text}',
        f'- 未解决原因：{error_text}。', '',
        '50阶二阶结构坐标对应100个一阶极点。六阶自由—自由刚体模态包含位移和速度状态，'
        '七条近零根不代表额外七阶结构模态。刚体近零运动对微小残余刚度及低频气动处理敏感。'
        +structure_text, '',
        comparison_text+'离线零频气动项由最低三个频点外推，不能将其当成Nastran实际迭代内部的零频矩阵。'
        +missing_text, '',
        '目前不建议为此修改蒙皮或连接。下一步需要先确认能否导出FA1零频矩阵与缺失振型；'
        '若需要额外原生求解，应另行取得授权。', '',
        '匹配的开环正增长根保留；正增长本身不构成状态空间实现失败。'
        '未变形线性气动、暂定IMU及执行机构参数不等同于完整飞行动力学或闭环验证。', '',
        '网格和模态数量复核：NOT_RUN；EPS单点对照：DIAGNOSTIC_ONLY，完整容差收敛：NOT_RUN。']
    (analysis/'rigid_root_diagnosis.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    (analysis/'文件说明.txt').write_text('rigid_root_diagnosis.md：诊断结论；analysis_summary.json：机器可读状态。\n'
        'native_poles.csv、native_pole_comparison.csv：新原生极点及状态空间对照，单位s^-1。\n'
        'rigid_stiffness_signs.csv、diagnostic_stiffness_signs.csv：SOL103、SOL145模态表与原生KHH对照，单位s^-2。\n'
        'near_root_comparison.csv：两次原生近零极点的最近数值对照，不代表分支身份。\n'
        'pk_zero_trace.csv：DIAG 39的零频原生极点；zero_trace_vs_operator_near.csv：与离线算子的数值对照。\n'
        'rigid_stiffness_variants.csv：原KHH、带符号模态值及刚体块置零的内存敏感性，仅用于诊断。\n'
        'pk_iteration_excerpt.txt：F06迭代频率摘录；其余CSV为拟合、闭合及低频核对。\n', encoding='utf-8')
    adoption = (f'父目录 {root}，算例 Ma4_30km_1g_ASE，文件 results_analysis/ase_state_space.npz'
                if summary.get('ASE_STATE_SPACE_VALIDATED') else '无（完整极点验证未通过或尚未完成）')
    (root/'任务说明.txt').write_text(
        f'最终采用任务：{adoption}。诊断父目录 {root}；算例 native_pk_check；网格7296；PK EPS=1e-7；'
        f'状态 {summary["status"]}；报告 results_analysis/rigid_root_diagnosis.md。\n'
        '任务引用与复用关系：内部板修订结构／SOL103 → 本诊断 → 结构及模态来源，只读复核；\n'
        '原Ma4／30 km SOL145 → 本诊断 → 气动、44点频率表与原生基准，只读复核；\n'
        '原1g配平与ASE候选 → 本诊断 → 配平偏置、RFA及状态空间，只读复用；\n'
        '原极点复核 native_pk_check → 本诊断 → EPS=1e-5原生对照，只读复用；\n'
        'native_pk_check → results_analysis → EPS=1e-7及DIAG 39一次诊断。\n'
        '本任务不修改结构，不替换既有静气弹或颤振基准；开环不稳定根保留。\n', encoding='utf-8')


def run_diagnostic(config, *, run_requested=False, postprocess_only=False):
    repair.require(not (run_requested and postprocess_only), '--run与--postprocess-only互斥。')
    root = settings(config)
    paths = audit.paths_for(config.base_dir)
    interface = config.base_dir/config.ase_ma4_1g_trim['source_interface_dir']
    trim_root = config.base_dir/'output'/repair.SOURCE_TRIM
    baseline = config.base_dir/'output'/BASELINE
    before = preserve_snapshot(paths, (interface, trim_root, baseline))
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    summary = dict(label=LABEL, status='PREPARING', ASE_STATE_SPACE_VALIDATED=False,
        native_status='NOT_RUN', native_pole_status='NOT_RUN', trim_numerical_status='NOT_RUN',
        solver_calls=0, solver_calls_total=0, final_case=None, final_directory=None,
        mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
        tolerance_convergence_status='NOT_RUN', diagnostic_eps=1e-7, baseline_eps=1e-5,
        flight=trim_task.FLIGHT, postprocess_only=bool(postprocess_only))
    iteration_lines = []
    try:
        audit.ensure_windows_username()
        _, source, physical_basis = audit.load_source(paths)
        iface = audit.read_json(interface/'results_analysis/analysis_summary.json')
        repair.require(iface.get('status') == 'PASS_WITH_ASSUMED_IMU'
            and iface.get('full_modal_basis_alignment_status') == 'PASS_PHYSICAL_RECONSTRUCTION',
            '50阶物理基底或暂定IMU接口未通过。')
        trim_summary = audit.read_json(trim_root/'results_analysis/analysis_summary.json')
        repair.require(trim_summary.get('trim_numerical_status') == 'PASS'
            and trim_summary.get('source_preservation_status') == 'PASS', '来源1g配平数值状态未通过。')
        old_inputs = trim_task.prepare_inputs(trim_root, trim_task.expected_inputs(paths), postprocess_only=True)
        repair.require(fresh_native(trim_root/'mesh_7296', 144, old_inputs), '1g原生结果缺失或早于输入。')
        native.completed(trim_root/'mesh_7296', 'main_sol144', zona=True)
        baseline_summary = audit.read_json(baseline/'results_analysis/analysis_summary.json')
        repair.require(baseline_summary.get('native_export_status') == 'PASS', '原EPS基准原生导出未通过。')
        directory = prepare_native(root, baseline, read_only=postprocess_only)
        if not (run_requested or postprocess_only):
            summary['status'] = 'PREPARED_NOT_RUN'
        else:
            trim = trim_task.read_one_g(config, source, trim_root/'mesh_7296', analysis)
            repair.require(trim['elevator_status'] == 'WITHIN_ELEVATOR_LIMIT', '1g舵偏越限。')
            summary['trim_numerical_status'] = 'PASS'
            flight = audit.check_flight(paths, ProjectConfig.from_json(paths['config']), source)
            bases = audit.check_native_bases(paths, source)
            aero = audit.check_aero_control(paths, source, bases)
            _, mass, stiffness = read_native_basis(paths['scan']/'native_basis.op4', 50)
            candidate = trim_root/'results_analysis/ase_state_space_candidate.npz'
            data, quality, fits, points, closure, params = repair.check_candidate(
                candidate, aero['matrix_path'], interface, mass, stiffness, flight, trim)
            old_dir = baseline/'native_pk_check'
            old_roots, old_export = repair.native_export_roots(old_dir, paths, source, mass,
                                                                physical_basis, flight, aero)
            _, _, baseline_khh = read_native_basis(old_dir/'native_basis.op4', 50)
            modal_values = read_modal_eigenvalues_f06(old_dir/'main_sol145.f06')
            signs = stiffness_audit(source['modes'], modal_values, baseline_khh)
            state.write_rows(analysis/'rigid_stiffness_signs.csv', signs)
            abs_rel = max(abs(abs(r['sol145_eigenvalue_per_s2'])-r['native_khh_per_s2'])
                / max(abs(r['sol145_eigenvalue_per_s2']), 1e-300) for r in signs)
            summary.update(mass_kg=float(source['mass']['mass_kg']), quality=quality,
                rigid_sign_difference_modes=[r['mode'] for r in signs if r['kind'] == 'RIGID'
                                             and r['sign_difference_sol145_khh']],
                khh_absolute_eigenvalue_max_relative_difference=abs_rel,
                baseline_native_export=old_export)
            if run_requested and not (directory/'solver_attempt.json').exists():
                summary.update(status='RUNNING_NATIVE', native_status='PREPARING')
                write_outputs(root, summary)
            result = run_once(directory, config, run_requested=run_requested)
            summary.update(native_status=result['status'], solver_calls=result['solver_calls'],
                           solver_calls_total=result['solver_calls_total'])
            if result['status'] == 'RUNNING':
                summary.update(status='RUNNING_NATIVE', error='原生诊断仍在运行。',
                    source_preservation_status='PASS' if before == preserve_snapshot(paths, (interface, trim_root, baseline)) else 'FAIL')
                write_outputs(root, summary)
                return summary
            repair.require(result['status'] == 'PASS', result.get('error', '原生诊断尚未完成。'))
            summary['tolerance_status'] = 'DIAGNOSTIC_ONLY'
            iteration, iteration_lines, zero_trace = iteration_evidence(directory/'main_sol145.f06')
            summary.update(iteration_status=iteration['status'], iteration=iteration)
            state.write_rows(analysis/'pk_zero_trace.csv', zero_trace)
            roots, exported = repair.native_export_roots(directory, paths, source, mass,
                physical_basis, flight, aero, variable_root_count=True)
            _, _, diagnostic_khh = read_native_basis(directory/'native_basis.op4', 50)
            new_signs = stiffness_audit(source['modes'], read_modal_eigenvalues_f06(directory/'main_sol145.f06'), diagnostic_khh)
            state.write_rows(analysis/'diagnostic_stiffness_signs.csv', new_signs)
            new_paths = dict(paths, case=directory)
            with np.load(aero['matrix_path'], allow_pickle=False) as z:
                source_k, source_q = z['reduced_frequencies'].copy(), z['Qhh'].copy()
            table, table_info = state.pk_table_comparison(new_paths, source_k, source_q, roots,
                mass, stiffness, flight['dynamic_pressure_pa'], float(data['tau_s']))
            subspaces = repair.native_real_subspace_diagnostic(roots, data,
                enable_reconstruction=table_info['status'] == 'PASS')
            numerical, _, _, _ = system_eigensystem(data['A'], mass, stiffness, params)
            comparison, additional, poles_ok = state.compare_with_near_zero_groups(roots, numerical, mass)
            near_rows, near_info, sensitivity = repair.low_frequency_diagnostic(data)
            variants = rigid_stiffness_variants(data, modal_values)
            variant_counts = {name: dict(real=sum(r['variant'] == name and abs(r['imag_per_s']) <= 1e-6 for r in variants),
                complex=sum(r['variant'] == name and abs(r['imag_per_s']) > 1e-6 for r in variants))
                for name in ('NATIVE_KHH', 'SIGNED_MODAL_VALUES', 'ZERO_RIGID_BLOCK')}
            try:
                singular_values = rigid_static_singular_values(data)
                singular_status = 'DIAGNOSTIC_ONLY'
            except (ValueError, np.linalg.LinAlgError) as exc:
                singular_values, singular_status = None, 'NOT_AVAILABLE: '+str(exc)
            nearest, near_summary = near_root_comparison(old_roots, roots)
            root_rows = repair._root_rows(roots)
            repair.require(len(root_rows) == 100, '新原生完整极点数量不是100。')
            for name, rows in [('native_poles.csv', root_rows), ('native_pole_comparison.csv', comparison),
                ('additional_state_poles.csv', additional), ('near_root_comparison.csv', nearest),
                ('zero_trace_vs_operator_near.csv', trace_operator_comparison(zero_trace, near_rows)),
                ('rigid_stiffness_variants.csv', variants),
                ('native_real_subspace.csv', subspaces), ('low_frequency_comparison.csv', near_rows),
                ('rigid_stiffness_sensitivity.csv', sensitivity), ('native_pk_table_comparison.csv', table),
                ('rfa_fit_summary.csv', fits), ('rfa_frequency_residual.csv', points), ('state_space_closure.csv', closure)]:
                state.write_rows(analysis/name, rows)
            reasons = repair.validation_reasons(quality, poles_ok, table_info, 'PASS')
            valid = not reasons
            target = analysis/('ase_state_space.npz' if valid else 'ase_state_space_candidate.npz')
            if valid:
                data['validated'] = np.array(True)
                np.savez_compressed(target, **data)
            else:
                shutil.copyfile(candidate, target)
                official = analysis/'ase_state_space.npz'
                if official.is_file():
                    official.unlink()
            summary.update(status='PASS' if valid else 'ASE_UNRESOLVED', ASE_STATE_SPACE_VALIDATED=valid,
                adoption_status='VALIDATED' if valid else 'DIAGNOSTIC_ONLY',
                final_case='Ma4_30km_1g_ASE' if valid else None, final_directory=str(analysis) if valid else None,
                state_space_file=str(target), native_export=exported, native_pole_count=len(root_rows),
                native_pole_status='PASS' if poles_ok else 'UNRESOLVED', interpolation=table_info,
                near_native_comparison=near_summary, low_frequency_diagnostic=near_info,
                rigid_stiffness_variant_counts=variant_counts,
                zero_frequency_native_operator_status='NOT_EXPORTED',
                rigid_static_singular_values=singular_values, rigid_static_status=singular_status,
                iteration_status=iteration['status'], iteration=iteration,
                near_zero_native_roots=[dict(branch=r['branch'], type=r['root_type'],
                    real_per_s=float(r['eigenvalue_real']), imag_per_s=float(r['eigenvalue_imag']))
                    for r in roots if abs(complex(r['eigenvalue_real'], r['eigenvalue_imag'])) <= 1e-3],
                matched_native_positive_roots=[dict(branch=r['native_branch'], real_per_s=float(r['lambda_native_real']),
                    imag_per_s=float(r['lambda_native_imag'])) for r in comparison
                    if r['status'] == 'PASS' and r['lambda_native_real'] > 0],
                open_loop_growth_status=('POSITIVE_NATIVE_ROOTS_PRESENT'
                    if any(r['eigenvalue_real'] > 0 for r in roots) else 'NO_POSITIVE_NATIVE_ROOT_RECORDED'),
                matched_root_records=sum(r['status'] == 'PASS' for r in comparison),
                unverified_root_records=sum(r['status'] != 'PASS' for r in comparison),
                unverified_native_branches=[r['native_branch'] for r in comparison if r['status'] != 'PASS'],
                error=None if valid else '；'.join(reasons)+'。')
        summary['source_preservation_status'] = 'PASS' if before == preserve_snapshot(paths, (interface, trim_root, baseline)) else 'FAIL'
        repair.require(summary['source_preservation_status'] == 'PASS', '来源文件被修改。')
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc), ASE_STATE_SPACE_VALIDATED=False,
                       final_case=None, final_directory=None)
        official = analysis/'ase_state_space.npz'
        if official.is_file():
            official.unlink()
        summary['source_preservation_status'] = 'PASS' if before == preserve_snapshot(paths, (interface, trim_root, baseline)) else 'FAIL'
    write_outputs(root, summary, iteration_lines)
    return summary
