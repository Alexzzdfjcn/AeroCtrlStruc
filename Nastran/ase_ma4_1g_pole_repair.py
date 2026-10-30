"""Independent Ma4/30 km ASE root audit; at most one targeted SOL145."""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment

from config import ProjectConfig
from Nastran import ase_ma4_1g_state as state
from Nastran import ase_ma4_1g_trim as trim_task
from Nastran import ase_single_point_interface as audit
from Nastran import current_flutter as native
from Nastran.ase_actuator import read_matrices
from Nastran.ase_single_point_resolution import preserve_snapshot
from Nastran.ase_state_space import system_eigensystem
from Nastran.flutter_speed import read_native_basis
from Nastran.rfa_conversion import conversion_settings, realization_closure, residual_audit
from Nastran.roger_rfa import evaluate, low_frequency_constraints, realize
from Nastran.runner.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.structure_native import native_mass_properties_f06

OUTPUT = 'MA37_internal_plate_Ma4_1g_ase_root_repair'
LABEL = 'ASE_MA4_1G_POLE_REPAIR'
SOURCE_TRIM = 'MA37_internal_plate_Ma4_1g_trim_ase_state_space'
SCRATCH = 'D:/SCRATCH/MA37_Ma4_ase_root_repair'


def require(value, message):
    if not value:
        raise ValueError(message)


def settings(config):
    root = config.output_dir_path
    parent = (config.base_dir/'output').resolve()
    require(not root.is_symlink() and root.name == OUTPUT and root.parent.resolve() == parent,
            '极点复核输出必须是指定独立目录。')
    root = root.resolve()
    require(root.parent == parent and root.name == OUTPUT, '极点复核输出路径不安全。')
    opts = config.ase_ma4_1g_trim
    require(config.unit_system == 'SI' and opts.get('normal_modes') == 50
        and opts.get('target_upward_load_factor') == 1.
        and opts.get('source_result_dir') == 'output/MA37_internal_plate_revised_Ma4_AoA10'
        and opts.get('source_interface_dir') == 'output/MA37_ase_single_point_ma4_interface_resolution'
        and opts.get('pole_scratch') == SCRATCH, '模型、来源或scratch配置不一致。')
    for key, expected in [('aepress_mach', 4.), ('rho_inf', .01801), ('v_inf', 1207.2228),
                          ('q_inf', 13123.768934), ('sol144_aestol', 1e-8),
                          ('sol144_load_epsilon_limit', 1e-5)]:
        require(math.isclose(float(getattr(config, key)), expected, rel_tol=1e-12), '工况不一致：'+key)
    require([opts.get(k) for k in ('actuator_natural_frequency_hz', 'actuator_damping_ratio',
        'actuator_dc_gain', 'actuator_parameter_status', 'lag_count_candidates')]
        == [20., .7, 1., 'VERIFICATION_ONLY', [6, 8, 10, 12]], '执行机构或拟合设置不一致。')
    expected_args = ['memory=16gb', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
        'sysfield=scr*(buffio=yes,raw=yes)', 'sdir='+SCRATCH.lower()]
    require([str(arg).lower() for arg in config.nastran_command_args] == expected_args,
            'SOL145命令参数或独立scratch不一致。')
    return root


def _same_or_write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.is_file() and path.read_bytes() == contents, '已有诊断输入与来源不一致：'+str(path))
    else:
        path.write_bytes(contents)


def prepare_native(root, paths):
    """Keep the original physical deck; add only the existing PK-vector export."""
    directory = root/'native_pk_check'
    source = paths['case']/'main_sol145.bdf'
    deck = source.read_text(encoding='ascii')
    marker = "ALTER 'sys108 = getsys'"
    require(deck.count(marker) == 1 and deck.count('ENDALTER') >= 1, '原生FLUTTER导出位置未确认。')
    addition = ("ALTER 'EQUIVX.*KXHH'\nOUTPUT4 KXHH,,,,//0/91/0//17 $\nTABPT BXHH// $\n")
    pos = deck.find('ENDALTER', deck.find(marker))
    deck = ("ASSIGN OUTPUT4='native_pk_vectors.op4',UNIT=91,FORM=FORMATTED\n"
            + deck[:pos] + addition + deck[pos:])
    for name in ('structure.bdf', 'aero_flutter.bdf'):
        _same_or_write(root/name, (paths['flutter']/name).read_bytes())
    _same_or_write(directory/'flutter_parameters.bdf', (paths['case']/'flutter_parameters.bdf').read_bytes())
    _same_or_write(directory/'main_sol145.bdf', deck.encode('ascii'))
    return directory


def capability_check(root):
    """Confirm the existing formatted export retains digits lost in complex64."""
    old = root/'output/MA37_ase/stage4/native_pk_vectors.op4'
    data = read_matrices(old, ['KXHH']).get('KXHH')
    require(data is not None and data.ndim == 2 and data.shape[0] >= 50
        and np.iscomplexobj(data) and data.dtype.itemsize >= 16 and np.isfinite(data).all(),
        '既有KXHH高精度导出能力未确认。')
    digit_difference = _relative(data.astype(np.complex64).astype(np.complex128), data)
    require(digit_difference > 0, '既有KXHH未显示超过complex64的可读取数位。')
    return dict(path=str(old), dimensions=list(data.shape), dtype=str(data.dtype),
                difference_after_complex64_rounding=digit_difference,
                status='EXPORT_CAPABILITY_ONLY_NOT_CURRENT_MODEL_DATA')


def scratch_check(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(path).free >= 50*1024**3, 'SOL145 scratch可用空间不足50 GiB。')
    probe, renamed = path/'ma37_pole_probe.tmp', path/'ma37_pole_probe_renamed.tmp'
    require(not probe.exists() and not renamed.exists(), 'scratch探针路径已存在。')
    try:
        probe.write_bytes(b'MA37')
        probe.replace(renamed)
        require(renamed.read_bytes() == b'MA37', 'scratch读写校验失败。')
    finally:
        for item in (probe, renamed):
            if item.is_file():
                item.unlink()


def _relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def check_candidate(path, matrix_path, interface, mass, stiffness, flight, trim):
    with np.load(path, allow_pickle=False) as z:
        data = {name: z[name].copy() for name in z.files}
    with np.load(matrix_path, allow_pickle=False) as z:
        ks, qhh, qdelta = z['reduced_frequencies'], z['Qhh'], z['Qhdelta']
        require(qhh.shape == (91, 50, 50) and qdelta.shape == (91, 50), '气动或舵面矩阵不完整。')
        indices = []
        for wave in data['k']:
            found = np.flatnonzero(np.isclose(ks, wave, rtol=1e-12, atol=1e-14))
            require(len(found) == 1, '候选频点未与91点来源一一对应。')
            indices.append(int(found[0]))
        expected = np.concatenate([qhh[indices], qdelta[indices, :, None]], axis=2)
    require(data['native_Q'].shape == expected.shape and np.isfinite(expected).all()
        and np.allclose(data['native_Q'], expected, rtol=1e-11, atol=1e-12), '候选气动矩阵与来源不一致。')
    require(np.allclose(data['mass'], mass, rtol=1e-10, atol=1e-10)
        and np.allclose(data['stiffness'], stiffness, rtol=1e-10, atol=1e-8), '候选结构模态基底不一致。')
    require(np.isclose(float(data['dynamic_pressure_pa']), flight['dynamic_pressure_pa'], rtol=1e-9)
        and np.isclose(float(data['tau_s']), flight['half_chord_m']/flight['velocity_m_s'], rtol=1e-10)
        and np.isclose(float(data['trim_alpha_rad']), trim['values']['ANGLEA'], rtol=1e-12)
        and np.isclose(float(data['trim_elevator_rad']), trim['values']['ELEV'], rtol=1e-12),
        '候选配平偏置或动压不一致。')
    require(all(np.isfinite(data[k]).all() for k in ('A', 'B', 'C', 'D', 'coefficients', 'beta', 'k')),
        '候选矩阵存在非有限值。')
    gates = conversion_settings(dict(lag_counts=[6, 8, 10, 12]))
    train, holdout, blind = state.frequency_split(len(data['k']))
    fitted = evaluate(data['coefficients'], data['beta'], 1j*data['k'])
    fit_rows, point_rows = [], []
    for name, ix in [('TRAIN', train), ('HOLDOUT', holdout), ('BLIND', blind)]:
        summary, points = residual_audit(data['k'], data['native_Q'], fitted, gates,
                                         indices=ix, label=name, rigid_count=6)
        fit_rows.extend(summary)
        point_rows.extend(points)
    params = dict(omega_rad_s=2*math.pi*20., damping_ratio=.7, dc_gain=1.)
    a, b, effective, info = realize(mass, data['damping'], stiffness, data['coefficients'],
        data['beta'], float(data['dynamic_pressure_pa']), float(data['tau_s']), params)
    with np.load(interface/'results_analysis/basis_transform.npz', allow_pickle=False) as z:
        c, d = state.outputs(a, b, z['imu_pitch_angle_per_aero_coordinate'],
                             z['imu_z_displacement_per_aero_coordinate'])
    errors = {name: _relative(data[name], value) for name, value in [('A', a), ('B', b), ('C', c), ('D', d),
                                                     ('effective_mass', effective)]}
    require(max(errors.values()) <= 1e-11, '候选状态空间重建与已存矩阵不一致。')
    waves = data['k'][[max(3, len(data['k'])//4), len(data['k'])//2, len(data['k'])-2]]
    _, closure = realization_closure(a, b, effective, mass, data['damping'], stiffness,
        data['coefficients'], data['beta'], waves, float(data['dynamic_pressure_pa']),
        float(data['tau_s']), params)
    quality = dict(rfa_fit_status='PASS' if all(r['status'] == 'PASS' for r in fit_rows) else 'FAIL',
        effective_mass_status='PASS' if info['condition_number'] <= 1e8
            and info['linear_solve_relative_residual'] <= 1e-10 else 'FAIL',
        realization_closure_status='PASS' if all(r['status'] == 'PASS' for r in closure) else 'FAIL',
        realization_rebuild_relative_errors=errors, state_count=len(a), lag_count=len(data['beta']),
        pressure_application='UNIT_PRESSURE_GAF_MULTIPLIED_BY_Q_ONCE')
    return data, quality, fit_rows, point_rows, closure, params


def low_frequency_diagnostic(data):
    mass, stiffness, a = data['mass'], data['stiffness'], data['A']
    q, tau = float(data['dynamic_pressure_pa']), float(data['tau_s'])
    q0, slope = low_frequency_constraints(data['k'], data['native_Q'][:, :, :50])
    k0, c0 = stiffness-q*q0, -q*tau*slope
    zero, ident = np.zeros_like(mass), np.eye(len(mass))
    left = np.block([[zero, ident], [-k0, -c0]])
    right = linalg.block_diag(ident, mass)
    values, vectors = linalg.eig(left, right)
    ss_values, ss_vectors = linalg.eig(a)
    p = np.flatnonzero(abs(values) <= 1e-3)
    s = np.flatnonzero(abs(ss_values) <= 1e-3)
    require(len(p) == len(s) and len(p) > 0, '低频算子与候选状态近零根数量不一致。')
    ii, jj = linear_sum_assignment(abs(values[p, None]-ss_values[None, s]))
    rows = [dict(operator_real=float(values[p[i]].real), operator_imag=float(values[p[i]].imag),
        state_real=float(ss_values[s[j]].real), state_imag=float(ss_values[s[j]].imag),
        absolute_difference_per_s=float(abs(values[p[i]]-ss_values[s[j]]))) for i, j in zip(ii, jj)]
    weights = np.sqrt(np.diag(mass))[:, None]
    x, y = weights*vectors[:len(mass), p], weights*ss_vectors[:len(mass), s]
    x /= np.maximum(np.linalg.norm(x, axis=0), 1e-30)
    y /= np.maximum(np.linalg.norm(y, axis=0), 1e-30)
    ranks = []
    for cutoff in (1e-5, 1e-7, 1e-9):
        xb, yb = linalg.orth(x, rcond=cutoff), linalg.orth(y, rcond=cutoff)
        mac = float(min(linalg.svdvals(xb.conj().T@yb))**2) if xb.shape[1] == yb.shape[1] else 0.
        ranks.append(dict(rcond=cutoff, operator_rank=xb.shape[1], state_rank=yb.shape[1], subspace_mac=mac))
    # Probe the already verified rigid-body residual stiffness in a local copy.
    # This is not a replacement structural model or an accepted pole comparison.
    trial = stiffness.copy()
    rigid_block = trial[:6, :6].copy()
    trial[:6, :6] = 0.
    trial_values = linalg.eigvals(np.block([[zero, ident], [-(trial-q*q0), -c0]]), right)
    trial_near = trial_values[abs(trial_values) <= 1e-3]
    sensitivity = [dict(eigenvalue_real_per_s=float(value.real), eigenvalue_imag_per_s=float(value.imag))
                   for value in sorted(trial_near, key=lambda value: (value.real, value.imag))]
    return rows, dict(status='DIAGNOSTIC_ONLY_NOT_NATIVE_ROOT_EQUIVALENCE',
        max_difference_per_s=max(r['absolute_difference_per_s'] for r in rows), rank_sensitivity=ranks,
        rigid_stiffness_sensitivity=dict(status='DIAGNOSTIC_ONLY',
            largest_original_rigid_stiffness=float(np.max(abs(rigid_block))),
            original_near_real_count=int(sum(abs(values[p].imag) <= 1e-6)),
            original_near_complex_count=int(sum(abs(values[p].imag) > 1e-6)),
            trial_near_real_count=int(sum(abs(trial_near.imag) <= 1e-6)),
            trial_near_complex_count=int(sum(abs(trial_near.imag) > 1e-6)))), sensitivity


def native_real_subspace_diagnostic(roots, data, *, enable_reconstruction=False):
    """Audit low-frequency operator spaces without inventing native vectors."""
    mass, stiffness = data['mass'], data['stiffness']
    q, tau = float(data['dynamic_pressure_pa']), float(data['tau_s'])
    q0, slope = low_frequency_constraints(data['k'], data['native_Q'][:, :, :50])
    k0, c0 = stiffness-q*q0, -q*tau*slope
    k = data['k'][:2]
    samples = data['native_Q'][:2, :, :50]
    x = k**2
    weights2 = np.array([-x[1]/(x[0]-x[1]), -x[0]/(x[1]-x[0])])
    q0_two = np.einsum('i,ijk->jk', weights2, samples.real)
    slope_two = np.einsum('i,ijk->jk', weights2, samples.imag/k[:, None, None])
    scale = 1/np.sqrt(np.maximum(abs(np.diag(k0)), 1.))
    modal_weights = np.sqrt(np.diag(mass))
    result = []
    for row in roots:
        if row['root_type'] != 'real':
            continue
        pole = float(row['eigenvalue_real'])
        matrix = k0+pole*c0+pole**2*mass
        balanced = scale[:, None]*matrix*scale[None, :]
        _, singular, vh = linalg.svd(balanced)
        selected = singular <= max(1e-10, 1e-6*singular[0])
        if not selected.any():
            selected[-1] = True
        space = linalg.orth(scale[:, None]*vh[selected].conj().T)
        space_denominator = (np.linalg.norm(k0@space) + abs(pole)*np.linalg.norm(c0@space)
                             + pole**2*np.linalg.norm(mass@space))
        space_residual = float(np.linalg.norm(matrix@space)/max(space_denominator, 1e-30))
        matrix_two = stiffness-q*q0_two-pole*q*tau*slope_two+pole**2*mass
        two_point_residual = float(np.linalg.norm(matrix_two@space)/max(space_denominator, 1e-30))
        item = dict(branch=row['branch'], native_origin=row.get('summary_origin', 'FLUTTER_SUMMARY'),
            eigenvalue_real_per_s=pole, vector_origin=row.get('vector_origin', 'NOT_REPORTED'),
            reconstructed_space_rank=space.shape[1],
            operator_global_residual=float(np.linalg.norm(matrix@space)/max(np.linalg.norm(matrix)*np.linalg.norm(space), 1e-30)),
            reconstructed_force_scaled_residual=space_residual,
            two_point_extrapolation_force_scaled_residual=two_point_residual,
            native_vector_subspace_mac=None, native_force_scaled_residual=None,
            reconstructed_space_status='DIAGNOSTIC_ONLY_NOT_NATIVE_EIGENVECTOR')
        if (enable_reconstruction and 'matching_vector' not in row and space.shape[1] == 1
                and space_residual <= 1e-6 and two_point_residual <= 1e-6):
            weighted = modal_weights[:, None]*space
            row['aligned_root_subspace'] = linalg.orth(weighted)
            row['reconstruction_verified'] = True
            item['reconstructed_space_status'] = 'VERIFIED_LOW_FREQUENCY_SPACE_NOT_NATIVE_EIGENVECTOR'
        if 'matching_vector' in row:
            vector = np.asarray(row.get('coordinates', row['matching_vector']/modal_weights))
            vector = vector/max(np.linalg.norm(vector), 1e-30)
            weighted_space = linalg.orth(modal_weights[:, None]*space)
            weighted_vector = modal_weights*vector
            weighted_vector /= max(np.linalg.norm(weighted_vector), 1e-30)
            item['native_vector_subspace_mac'] = float(np.linalg.norm(weighted_space.conj().T@weighted_vector)**2)
            denominator = (np.linalg.norm(k0@vector) + abs(pole)*np.linalg.norm(c0@vector)
                           + pole**2*np.linalg.norm(mass@vector))
            item['native_force_scaled_residual'] = float(np.linalg.norm(matrix@vector)/max(denominator, 1e-30))
        result.append(item)
    return result


def native_export_roots(directory, paths, source, mass, physical_basis=None, flight=None, aero_info=None,
                        *, variable_root_count=False):
    native.completed(directory, 'main_sol145', zona=True)
    inputs = [directory/'main_sol145.bdf', directory/'flutter_parameters.bdf',
              directory.parent/'structure.bdf', directory.parent/'aero_flutter.bdf']
    require(native.fresh_native(directory, inputs), '新SOL145结果缺失或早于输入。')
    matrix_path = directory/'native_pk_vectors.op4'
    require(matrix_path.is_file() and matrix_path.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs),
            '新SOL145未产生有效KXHH。')
    mass_properties = native_mass_properties_f06(directory/'main_sol145.f06')
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        require(np.allclose(mass_properties[key], source['native_mass'][key], rtol=2e-6, atol=2e-6),
                '新SOL145质量口径不一致：'+key)
    changed = dict(paths, case=directory)
    bases = audit.check_native_bases(changed, source)
    require(physical_basis is not None and flight is not None and aero_info is not None,
            '新SOL145物理振型复核所需数据缺失。')
    if variable_root_count:
        projection, physical_roots = audit.check_physical_basis(
            changed, source, physical_basis, flight, aero_info, expected_count=None)
    else:
        projection, physical_roots = audit.check_physical_basis(changed, source, physical_basis, flight, aero_info)
        require(len(physical_roots) == 46, '新SOL145物理振型不完整。')
    transform = bases['transform_from_matrix_to_30km']
    roots = state.load_roots(changed, transform, mass)
    raw = read_matrices(matrix_path, ['KXHH']).get('KXHH')
    require(raw is not None and raw.ndim == 2 and raw.shape[0] == 50
        and np.iscomplexobj(raw) and np.isfinite(raw).all(), 'KXHH维度或有限性不合格。')
    aligned = np.linalg.solve(transform, raw)
    weighted = np.sqrt(np.diag(mass))[:, None]*aligned
    norms = np.linalg.norm(weighted, axis=0)
    require(np.isfinite(norms).all() and np.all(norms > 1e-30), 'KXHH存在零或非有限向量列。')
    weighted /= norms
    bxhh = read_bxhh(directory/'main_sol145.f06')
    require(len(bxhh) == raw.shape[1], 'BXHH根清单与KXHH列数不一致。')
    by_branch = {int(r['branch']): r for r in roots[:50]}
    paired = 0
    for j, record in enumerate(bxhh):
        root = by_branch.get(record['point'])
        require(root is not None, 'BXHH编号未出现在FLUTTER汇总中。')
        original = complex(root['eigenvalue_real'], abs(root['eigenvalue_imag']))
        value = complex(record['real'], abs(record['imag']))
        require(abs(value-original) <= max(1e-8, 2e-5*abs(original)), 'BXHH与FLUTTER汇总极点不一致。')
        vector_mac = float(abs(np.vdot(root['matching_vector'], weighted[:, j]))**2)
        require(root['root_type'] != 'oscillatory' or vector_mac >= .9999,
                '振荡根KXHH与原生F06模态坐标不一致。')
        root.update(coordinates=aligned[:, j], matching_vector=weighted[:, j],
            vector_origin='NATIVE_KXHH_BXHH_CONVERTED_TO_AERODYNAMIC_BASIS',
            native_kxhh_column=j+1, f06_vector_mac=vector_mac)
        paired += 1
    summary_real_vectors = [r['matching_vector'] for r in roots[:50] if r['root_type'] == 'real']
    summary_real = np.column_stack(summary_real_vectors) if summary_real_vectors else np.empty((50, 0))
    return roots, dict(status='PASS', vector_matrix_shape=list(raw.shape), vector_dtype=str(raw.dtype),
        summary_vector_matches=paired, summary_real_vector_rank=int(np.linalg.matrix_rank(summary_real)) if summary_real_vectors else 0,
        summary_real_vector_count=summary_real.shape[1], basis_alignment_residual=bases['alignment_residual'],
        physical_root_count=len(physical_roots),
        minimum_physical_root_mac=projection['minimum_root_mac'],
        maximum_physical_projection_residual=projection['maximum_physical_projection_residual'],
        supplemental_real_vector_status='NOT_REPORTED')


def read_bxhh(path):
    """Read the solver's six-word point records printed by TABPT BXHH."""
    lines = Path(path).read_text(errors='replace').splitlines()
    table = next((i for i, line in enumerate(lines) if re.search(r'TABLE\s+BXHH\b', line)), None)
    require(table is not None, '原生BXHH表缺失。')
    start = next((i+1 for i in range(table+1, len(lines)) if re.search(r'RECORD NO\.\s+2\s*$', lines[i])), None)
    require(start is not None, '原生BXHH根记录缺失。')
    words = {}
    for line in lines[start:]:
        if re.search(r'END OF\s+\d+\s+WORD RECORD', line):
            break
        match = re.match(r'^\s*(\d+)\)', line)
        if not match:
            continue
        first = int(match.group(1))
        for offset in range(10):
            token = line[9+12*offset:9+12*(offset+1)].strip()
            if token:
                try:
                    words[first+offset] = float(token.replace('D', 'E'))
                except ValueError as exc:
                    raise ValueError('BXHH根记录含非数值字段。') from exc
    require(words and sorted(words) == list(range(1, len(words)+1)) and len(words) % 6 == 0,
            'BXHH根记录不连续或不完整。')
    result = []
    for i in range(1, len(words)+1, 6):
        point, mode, real, imag, frequency, damping = (words[i+j] for j in range(6))
        require(np.isfinite([point, mode, real, imag, frequency, damping]).all()
            and point == int(point) and mode == int(mode) and point > 0 and mode > 0,
            'BXHH编号或数值无效。')
        result.append(dict(point=int(point), mode=int(mode), real=real, imag=imag,
                           frequency_hz=frequency, damping=damping))
    require(len({r['point'] for r in result}) == len(result), 'BXHH根编号重复。')
    return result


def optional_native_export(directory, paths, source, mass, config, *, run_requested, needed,
                           physical_basis=None, flight=None, aero_info=None):
    """Reuse accepted evidence or perform at most one invocation in this directory."""
    attempt = directory/'solver_attempt.json'
    if attempt.exists():
        attempt_state = json.loads(attempt.read_text(encoding='utf-8'))
        if attempt_state.get('status') == 'STARTED' and (directory/'.main_sol145.run.lock').exists():
            return None, dict(native_export_status='RUNNING', native_export_error='原生求解仍在运行。',
                              solver_calls=0, solver_calls_total=1)
        try:
            roots, details = native_export_roots(directory, paths, source, mass, physical_basis, flight, aero_info)
            return roots, dict(native_export_status='PASS', native_export=details,
                               solver_calls=0, solver_calls_total=1)
        except (OSError, ValueError, RuntimeError, KeyError, np.linalg.LinAlgError) as exc:
            return None, dict(native_export_status='FAIL', native_export_error=str(exc),
                              solver_calls=0, solver_calls_total=1)
    if not (run_requested and needed):
        return None, dict(native_export_status='NOT_RUN', solver_calls=0, solver_calls_total=0)
    existing = [directory/('main_sol145'+suffix) for suffix in ('.f04', '.f06', '.log', '.op2')]
    existing += [directory/'native_basis.op4', directory/'native_pk_vectors.op4']
    require(not any(path.exists() for path in existing), '检测到未登记的原生输出；保留文件并停止求解。')
    capability = capability_check(config.base_dir)
    scratch_check(config.ase_ma4_1g_trim['pole_scratch'])
    directory.mkdir(parents=True, exist_ok=True)
    attempt.write_text(json.dumps(dict(status='STARTED', solution=145), indent=2), encoding='utf-8')
    result = dict(export_capability=capability, solver_calls=1, solver_calls_total=1)
    try:
        run = run_nastran(directory, config, bdf_filename='main_sol145.bdf')
        native.completed(directory, 'main_sol145', run, zona=True)
        roots, details = native_export_roots(directory, paths, source, mass, physical_basis, flight, aero_info)
        attempt.write_text(json.dumps(dict(status='COMPLETE', solution=145), indent=2), encoding='utf-8')
        result.update(native_export_status='PASS', native_export=details)
        return roots, result
    except (OSError, ValueError, RuntimeError, TimeoutError, KeyError, np.linalg.LinAlgError) as exc:
        attempt.write_text(json.dumps(dict(status='FAIL', solution=145, error=str(exc)), indent=2), encoding='utf-8')
        result.update(native_export_status='FAIL', native_export_error=str(exc))
        return None, result


def _root_rows(roots):
    result = []
    for row in roots:
        signs = (1, -1) if row['root_type'] == 'oscillatory' else (0,)
        for sign in signs:
            result.append(dict(branch=row['branch'], origin=row.get('summary_origin', 'FLUTTER_SUMMARY'),
                root_type=row['root_type'], eigenvalue_real_per_s=row['eigenvalue_real'],
                eigenvalue_imag_per_s=sign*abs(row['eigenvalue_imag']), conjugate_sign=sign,
                frequency_hz=row['frequency_hz'], native_damping_g=row['nastran_damping_g'],
                vector_origin=row.get('vector_origin', 'NOT_REPORTED'),
                native_kxhh_column=row.get('native_kxhh_column'), f06_vector_mac=row.get('f06_vector_mac')))
    return result


def validation_reasons(quality, poles_ok, table_info, native_status):
    reasons = []
    if not poles_ok:
        reasons.append('原生近零实根／复根类型、重数或未输出振型尚未完成对照')
    if table_info.get('status') != 'PASS':
        reasons.append('原生气动频率表对照未通过')
    for key, description in [('rfa_fit_status', 'Roger频域拟合未通过'),
            ('effective_mass_status', '有效质量检查未通过'),
            ('realization_closure_status', '状态空间频域回收未通过')]:
        if quality.get(key) != 'PASS':
            reasons.append(description)
    if native_status in ('FAIL', 'RUNNING'):
        reasons.append('补充SOL145未完成原生验收')
    return reasons


def _write_outputs(root, summary):
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
        default=audit.json_value), encoding='utf-8')
    quality = summary.get('quality', {})
    diag = summary.get('low_frequency_diagnostic', {})
    native_detail = summary.get('native_export', {})
    def number(value):
        return f'{value:.6g}' if isinstance(value, (int, float)) else '未完成'
    native_near = summary.get('near_zero_native_real_roots', [])
    near_text = '；'.join(f'{r["branch"]}: {r["real_per_s"]:.8g}' for r in native_near) or '未完成'
    state_near = summary.get('near_zero_positive_roots', [])
    state_text = '；'.join(f'{r["real_per_s"]:.8g} {r["imag_per_s"]:+.8g}i' for r in state_near) or '无或未完成'
    ranks = diag.get('rank_sensitivity', [])
    rank_text = '；'.join(f'截断{r["rcond"]:.0e}时，算子秩{r["operator_rank"]}、状态空间秩{r["state_rank"]}、'
                         f'子空间MAC={r["subspace_mac"]:.6g}' for r in ranks) or '未完成'
    sensitivity = diag.get('rigid_stiffness_sensitivity', {})
    residuals = summary.get('native_near_force_residual_range')
    residual_text = f'{residuals[0]:.6g}～{residuals[1]:.6g}' if residuals else '未完成'
    report = [
        '# Ma4／30 km 1g 配平单点 ASE 极点核对', '',
        f'任务状态：**{summary["status"]}**；状态空间数值验证：**{summary["ASE_STATE_SPACE_VALIDATED"]}**。',
        f'本次调用求解器：{summary["solver_calls"]}次；本任务累计SOL145：'
        f'{summary.get("solver_calls_total", 0)}次；补充SOL145状态：{summary.get("native_export_status", "NOT_RUN")}。', '',
        '模型采用23,489.48 kg带蒙皮结构、50阶MASS模态和7296个气动box。'
        'Ma4、30 km，q=13123.768934 Pa；引用已通过法向1g及俯仰平衡的SOL144。',
        '扰动模型采用未变形模态与线性非定常气动力，配平变形和预应力不进入切线模型。', '',
        '## 结果与原因',
        f'原生完整结构极点：{summary.get("native_pole_count", "未完成")}；'
        f'颤振汇总代表根：{summary.get("summary_representatives", "未完成")}；'
        f'另列实根：{summary.get("supplemental_real_count", "未完成")}。',
        f'原生极点对照：**{summary.get("native_pole_status", "NOT_RUN")}**；'
        f'通过：{summary.get("matched_root_records", 0)} 条代表根记录，'
        f'未确认：{summary.get("unverified_root_records", 0)} 条代表根记录（振荡共轭对按一条计）。',
        f'原生近零实根（编号：实部，单位 s⁻¹）：{near_text}；'
        '状态空间及原生根类型不一致时按未解决记录。',
        f'状态空间近零正实部根（单位 s⁻¹）：{state_text}；'
        '其物理身份以极点对照状态为准，不据此宣称整机稳定。',
        '较不显著实根没有直接输出特征向量；表中保留其真实数值及重数，不把重构向量称作原生向量。',
        f'补充算例物理复振型：{native_detail.get("physical_root_count", "未完成")}组，'
        f'最小复MAC={number(native_detail.get("minimum_physical_root_mac"))}，'
        f'最大投影残差={number(native_detail.get("maximum_physical_projection_residual"))}；'
        f'近零汇总实根向量{native_detail.get("summary_real_vector_count", "未完成")}列，'
        f'独立秩{native_detail.get("summary_real_vector_rank", "未完成")}。',
        '近零重复根以向量子空间与重数检查；分组尺度1e-3 s⁻¹不作为极点误差或稳定性界限。',
        f'低频外推算子与状态空间近零根最大差：{number(diag.get("max_difference_per_s"))} s⁻¹；'
        '该对照是诊断结果，不能单独证明原生实根与状态空间复根等价。',
        f'低频位移子空间的秩敏感性：{rank_text}。',
        f'外推低频算子下原生近零向量的力项归一化残差范围：'
        f'{residual_text}；该值用于近零问题诊断，不是整机误差界。',
        f'30 km与气动矩阵来源的刚体刚度块相对差：'
        f'{number(summary.get("rigid_stiffness_source_relative_difference"))}。',
        f'只在诊断副本将六阶刚体的数值刚度块置零时，低频根类型的变化：'
        f'原算子有{sensitivity.get("original_near_real_count", "未完成")}条实根和'
        f'{sensitivity.get("original_near_complex_count", "未完成")}条复根；'
        f'诊断副本有{sensitivity.get("trial_near_real_count", "未完成")}条实根和'
        f'{sensitivity.get("trial_near_complex_count", "未完成")}条复根。'
        '该试验表明近零根对刚体数值刚度敏感，未修改实际模型，也不能单独认定原生根分类差异的原因。',
        f'Roger拟合：{quality.get("rfa_fit_status", "NOT_RUN")}；有效质量：'
        f'{quality.get("effective_mass_status", "NOT_RUN")}；状态空间回收：'
        f'{quality.get("realization_closure_status", "NOT_RUN")}。',
        '拟合保留训练／留出／盲检以及1% RMS、5%正常幅值点和近零绝对误差规则；广义气动力按单位动压记录，动压只乘一次。',
        '', '## 适用范围',
        '该模型保留六阶刚体和44阶弹性模态；机身非定常气动力、推力、完整飞行动力学和配平切线预应力不包含在内。'
        'IMU安装点和20 Hz执行机构是暂定建模假设，数值对照不等于闭环或硬件验证。',
        '网格、模态数量和求解容差复核均未开展。',
    ]
    if summary.get('error'):
        report += ['', '## 未解决项', str(summary['error'])]
    if summary.get('native_export_error'):
        report += ['', '补充SOL145或向量读取未完成：'+str(summary['native_export_error'])]
    (analysis/'ase_pole_repair_report.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    (analysis/'文件说明.txt').write_text(
        'analysis_summary.json：来源、工况、执行和验收状态。\n'
        'ase_pole_repair_report.md：中文核对结果及未解决项。\n'
        'native_poles.csv：100个原生结构极点，单位s⁻¹；重复根及共轭根保留。\n'
        'native_pole_comparison.csv、additional_state_poles.csv：原生与状态空间根对照。\n'
        'low_frequency_comparison.csv：外推低频算子与状态空间根的诊断对照，单位s⁻¹。\n'
        'native_real_subspace.csv：实根的低频重构空间及原生向量投影，仅供诊断。\n'
        'rigid_stiffness_sensitivity.csv：仅供诊断的零刚体数值刚度算子根，单位s⁻¹。\n'
        'rfa_fit_summary.csv、rfa_frequency_residual.csv、state_space_closure.csv：拟合和实现检查。\n'
        'ase_state_space_candidate.npz：未验证候选；ase_state_space.npz仅在完整验收通过时存在。\n', encoding='utf-8')
    case = '无；候选仅供诊断' if not summary['ASE_STATE_SPACE_VALIDATED'] else 'Ma4_30km_1g_ASE'
    sources = summary.get('sources', {})
    (root/'任务说明.txt').write_text(
        f'最终采用任务：{case}\n父级任务：{root}\n网格：7296；原生PK EPS=1e-5；状态：{summary["status"]}\n'
        f'综合报告：{analysis/"ase_pole_repair_report.md"}\n\n任务引用与复用关系：\n'
        f'{sources.get("structure", "内部板修订structure.bdf")}及{sources.get("modal_op2", "SOL103 OP2")} → 本任务 → 50阶结构及质量基底 → 只读复核。\n'
        f'{sources.get("flutter_case", "Ma4／30 km SOL145")} → 本任务 → F06、OP2、native_basis.op4原生根和模态基底 → 只读复核。\n'
        f'{sources.get("aerodynamic_matrix", "历史Ma4单项气动与舵面矩阵")} → 本任务 → 91频点Qhh及Qhδ → 只读复核；宽Mach阶段仍取消。\n'
        f'{sources.get("trim_case", "1g配平SOL144")}及{sources.get("prior_candidate", "ASE候选")} → 本任务 → 配平偏置和待验证状态空间 → 只读复核。\n'
        f'{sources.get("basis_transform", "50阶基底及暂定IMU映射")} → 本任务 → 坐标转换和输出映射 → 只读复核。\n'
        f'native_pk_check → 本任务 → 可选同工况PK高精度向量 → {summary.get("native_export_status", "NOT_RUN")}。\n'
        'results_analysis → 原生根、拟合和状态空间的综合核对。\n', encoding='utf-8')


def run_repair(config, *, run_requested=False, postprocess_only=False):
    require(not (run_requested and postprocess_only), '--run与--postprocess-only互斥。')
    root = settings(config)
    paths = audit.paths_for(config.base_dir)
    interface = config.base_dir/config.ase_ma4_1g_trim['source_interface_dir']
    trim_root = config.base_dir/'output'/SOURCE_TRIM
    before = preserve_snapshot(paths, (interface, trim_root))
    summary = dict(label=LABEL, status='PREPARING', trim_numerical_status='NOT_RUN',
        ASE_STATE_SPACE_VALIDATED=False, solver_calls=0, solver_calls_total=0,
        native_export_status='NOT_RUN', native_pole_status='NOT_RUN', final_case=None, final_directory=None,
        mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
        flight=trim_task.FLIGHT, run_requested=bool(run_requested), postprocess_only=bool(postprocess_only))
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    try:
        audit.ensure_windows_username()
        _, source, physical_basis = audit.load_source(paths)
        iface = audit.read_json(interface/'results_analysis/analysis_summary.json')
        require(iface.get('status') == 'PASS_WITH_ASSUMED_IMU'
            and iface.get('full_modal_basis_alignment_status') == 'PASS_PHYSICAL_RECONSTRUCTION',
            '50阶物理基底或暂定IMU接口未通过。')
        old_summary = audit.read_json(trim_root/'results_analysis/analysis_summary.json')
        require(old_summary.get('trim_numerical_status') == 'PASS'
            and old_summary.get('source_preservation_status') == 'PASS', '来源1g配平数值状态未通过。')
        old_inputs = trim_task.prepare_inputs(trim_root, trim_task.expected_inputs(paths), postprocess_only=True)
        require(fresh_native(trim_root/'mesh_7296', 144, old_inputs), '1g原生结果缺失或早于输入。')
        native.completed(trim_root/'mesh_7296', 'main_sol144', zona=True)
        if not postprocess_only:
            directory = prepare_native(root, paths)
        else:
            directory = root/'native_pk_check'
        if not (run_requested or postprocess_only):
            summary['status'] = 'PREPARED_NOT_RUN'
        else:
            trim = trim_task.read_one_g(config, source, trim_root/'mesh_7296', analysis)
            require(trim['elevator_status'] == 'WITHIN_ELEVATOR_LIMIT', '1g舵偏越限。')
            summary['trim_numerical_status'] = 'PASS'
            flight = audit.check_flight(paths, ProjectConfig.from_json(paths['config']), source)
            bases = audit.check_native_bases(paths, source)
            aero = audit.check_aero_control(paths, source, bases)
            _, mass, stiffness = read_native_basis(paths['scan']/'native_basis.op4', 50)
            transform = bases['transform_from_matrix_to_30km']
            original_stiffness = transform.T@bases['stiffness_30km']@transform
            summary['rigid_stiffness_source_relative_difference'] = _relative(
                stiffness[:6, :6], original_stiffness[:6, :6])
            roots = state.load_roots(paths, bases['transform_from_matrix_to_30km'], mass)
            candidate = trim_root/'results_analysis/ase_state_space_candidate.npz'
            summary.update(mass_kg=float(source['mass']['mass_kg']), normal_modes=50,
                rigid_modes=6, elastic_modes=44, aero_boxes=7296,
                sources=dict(structure=str(paths['source']/'structure.bdf'),
                    modal_op2=str(Path(source['records']['modal_source_dir'])/'main_sol103.op2'),
                    flutter_case=str(paths['case']), aerodynamic_matrix=str(aero['matrix_path']),
                    trim_case=str(trim_root/'mesh_7296'), prior_candidate=str(candidate),
                    basis_transform=str(interface/'results_analysis/basis_transform.npz')))
            data, quality, fits, points, closure, params = check_candidate(
                candidate, aero['matrix_path'], interface, mass, stiffness, flight, trim)
            with np.load(aero['matrix_path'], allow_pickle=False) as matrix:
                source_k = matrix['reduced_frequencies'].copy()
                source_q = matrix['Qhh'].copy()
            table, table_info = state.pk_table_comparison(paths, source_k, source_q, roots,
                mass, stiffness, flight['dynamic_pressure_pa'], float(data['tau_s']))
            parameters = state._read_model(paths['case']/'flutter_parameters.bdf')
            original_k = sorted({float(k) for card in parameters.mkaeros for k in card.reduced_freqs})
            require(len(original_k) >= 3 and np.allclose(original_k[:3], data['k'][:3], rtol=1e-12, atol=1e-14),
                    '44点与候选矩阵的前三个低频点不一致。')
            subspaces = native_real_subspace_diagnostic(roots, data, enable_reconstruction=table_info['status'] == 'PASS')
            numerical, _, _, _ = system_eigensystem(data['A'], mass, stiffness, params)
            comparison, additional, poles_ok = state.compare_with_near_zero_groups(roots, numerical, mass)
            near_rows, near_info, sensitivity = low_frequency_diagnostic(data)
            if run_requested and not poles_ok and not (directory/'solver_attempt.json').exists():
                summary.update(status='RUNNING_NATIVE_EXPORT', trim_numerical_status='PASS', quality=quality,
                    native_pole_status='UNRESOLVED', native_export_status='PREPARING',
                    native_pole_count=100, low_frequency_diagnostic=near_info,
                    error='正在检查补充原生向量，尚未完成验收。')
                _write_outputs(root, summary)
            extra_roots, export = optional_native_export(directory, paths, source, mass, config,
                run_requested=run_requested, needed=not poles_ok,
                physical_basis=physical_basis, flight=flight, aero_info=aero)
            summary.update(export)
            if extra_roots is not None:
                roots = extra_roots
                subspaces = native_real_subspace_diagnostic(roots, data, enable_reconstruction=table_info['status'] == 'PASS')
                comparison, additional, poles_ok = state.compare_with_near_zero_groups(roots, numerical, mass)
            root_rows = _root_rows(roots)
            require(len(root_rows) == 100, '原生完整极点数量不是100。')
            near_force_residuals = [r['native_force_scaled_residual'] for r in subspaces
                if abs(r['eigenvalue_real_per_s']) <= 1e-3 and r['native_force_scaled_residual'] is not None]
            state.write_rows(analysis/'native_poles.csv', root_rows)
            state.write_rows(analysis/'native_pole_comparison.csv', comparison)
            state.write_rows(analysis/'additional_state_poles.csv', additional)
            state.write_rows(analysis/'low_frequency_comparison.csv', near_rows)
            state.write_rows(analysis/'native_real_subspace.csv', subspaces)
            state.write_rows(analysis/'rigid_stiffness_sensitivity.csv', sensitivity)
            state.write_rows(analysis/'native_pk_table_comparison.csv', table)
            state.write_rows(analysis/'rfa_fit_summary.csv', fits)
            state.write_rows(analysis/'rfa_frequency_residual.csv', points)
            state.write_rows(analysis/'state_space_closure.csv', closure)
            reasons = validation_reasons(quality, poles_ok, table_info, summary['native_export_status'])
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
            summary.update(status='PASS' if valid else 'ASE_UNRESOLVED',
                ASE_STATE_SPACE_VALIDATED=valid, adoption_status='VALIDATED' if valid else 'DIAGNOSTIC_ONLY',
                final_case='Ma4_30km_1g_ASE' if valid else None, final_directory=str(analysis) if valid else None,
                state_space_file=str(target), native_pole_count=len(root_rows),
                summary_representatives=sum(r.get('summary_origin') == 'FLUTTER_SUMMARY' for r in roots),
                supplemental_real_count=sum(r.get('summary_origin') == 'LESS_CRITICAL_REAL_ROOTS' for r in roots),
                native_pole_status='PASS' if poles_ok else 'UNRESOLVED', quality=quality,
                interpolation=table_info, low_frequency_diagnostic=near_info,
                native_near_force_residual_range=[min(near_force_residuals), max(near_force_residuals)]
                    if near_force_residuals else None,
                near_zero_native_real_roots=[dict(branch=r['branch'], real_per_s=float(r['eigenvalue_real']),
                    origin=r.get('summary_origin', 'FLUTTER_SUMMARY')) for r in roots
                    if r['root_type'] == 'real' and abs(r['eigenvalue_real']) <= 1e-3],
                near_zero_positive_roots=[dict(real_per_s=float(r['eigenvalue_real']),
                    imag_per_s=float(r['eigenvalue_imag'])) for r in numerical
                    if r['eigenvalue_real'] > 0 and abs(complex(r['eigenvalue_real'], r['eigenvalue_imag'])) <= 1e-3],
                matched_root_records=sum(r['status'] == 'PASS' for r in comparison),
                unverified_root_records=sum(r['status'] != 'PASS' for r in comparison),
                reconstructed_match_count=sum(r['status'] == 'PASS'
                    and r['identity'] == 'RECONSTRUCTED_LOW_FREQUENCY_SUBSPACE' for r in comparison),
                unverified_native_branches=[r['native_branch'] for r in comparison if r['status'] != 'PASS'],
                error=None if valid else '；'.join(reasons)+'。')
        summary['source_preservation_status'] = 'PASS' if before == preserve_snapshot(paths, (interface, trim_root)) else 'FAIL'
        require(summary['source_preservation_status'] == 'PASS', '来源文件被修改。')
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc), ASE_STATE_SPACE_VALIDATED=False,
                       final_case=None, final_directory=None)
        summary['source_preservation_status'] = 'PASS' if before == preserve_snapshot(paths, (interface, trim_root)) else 'FAIL'
        official = analysis/'ase_state_space.npz'
        if official.is_file():
            official.unlink()
    _write_outputs(root, summary)
    return summary
