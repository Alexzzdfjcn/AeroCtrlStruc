"""Trace low-k native cache reuse before admitting another RFA model family."""

from __future__ import annotations

from Nastran.output_layout import locate_result

from Nastran.output_layout import copy_result, output_entry, plot_path, read_result_text, result_is_file, unlink_result, write_result_text

import re
import shutil
from pathlib import Path

import numpy as np
from scipy import linalg

from Nastran.ase_actuator import csv_rows, read_matrices
from Nastran.ase_rfa_refinement import native_index, physical_alignment, prepare_deck
from Nastran.ase_state_space import require
from Nastran.ase_validation import file_hash, solver_messages
from Nastran.flutter_diagnostics import write_csv
from Nastran.runner.runner import _solver_output_lock, run_nastran


BLOCKS = {'HH': (slice(0, 50), slice(0, 50)),
          'CONTROL': (slice(0, 50), slice(50, 51)),
          'EL_CONTROL': (slice(6, 50), slice(50, 51)),
          'RB_EL': (slice(0, 6), slice(6, 50)),
          'EL_RB': (slice(6, 50), slice(0, 6))}


def low_k_plan(k):
    """Two geometric interior points on each plateau/jump edge, plus lower points."""
    k = np.asarray(k)
    require(len(k) >= 7 and np.all(np.diff(k) > 0), 'Invalid low-frequency baseline.')
    rows = [dict(k_requested=float(x), point_origin='ORIGINAL', role='DIAGNOSTIC',
                 reason='Preserve existing table; only low-k points are added') for x in k]
    for x in (k[0]/4, k[0]/2):
        rows.append(dict(k_requested=float(x), point_origin='NEW', role='DIAGNOSTIC',
                         reason='Below original minimum; not RFA training'))
    for a, b in zip(k[:5], k[1:6]):
        for fraction in (1/3, 2/3):
            rows.append(dict(k_requested=float(a*(b/a)**fraction), point_origin='NEW',
                role='DIAGNOSTIC', interval_low=float(a), interval_high=float(b),
                reason='Plateau/jump geometric interior; not RFA training'))
    return sorted(rows, key=lambda r: r['k_requested'])


def add_cache_trace(deck, *, unique_keys=False):
    """Override only database qualifiers, not the actual k passed to AMG/AMP."""
    text = read_result_text(deck, encoding='ascii')
    require(text.count("MESSAGE //'ASE GAF'") == 1, 'Missing native frequency export trace.')
    text = text.replace("MESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $",
        "MESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $\n"
        "MESSAGE //'ASE CACHE'/CNTR/MACHNO/KBAR/IKBAR/NOQHH/DOAMP $")
    # The original DMAP assignment remains; override after it, before presence checks.
    override = 'IKBAR=NINT(1.E8*KBAR) $\n' if unique_keys else ''
    text = text.replace('COMPILE FLUTTER SOUIN=MSCSOU NOLIST',
        'COMPILE FLUTTER SOUIN=MSCSOU NOLIST\n'
        "ALTER 'IKBAR=NINT'\n"+override)
    text = text.replace('DIAG 50',
        'COMPILE PFAERO SOUIN=MSCSOU NOLIST\n'
        "ALTER 'IKBAR=NINT'\n"+override+
        "ALTER 'DOAMG=.*NOAJJ0'\n"
        "MESSAGE //'ASE AIC'/MACHNO/KBAR/IKBAR/NOAJJ0/DOAMG $\n"
        'ENDALTER\nDIAG 50')
    write_result_text(deck, text, encoding='ascii')


def reuse_native_basis(deck, source):
    """Read every record: a purged INPUTT4 output does not advance the file."""
    require(list(read_matrices(source)) == ['MHH', 'BHH', 'KHH', 'EPHI',
            'D1JE', 'D2JE', 'GDKI', 'PHDH'], 'Unexpected frozen OP4 record order.')
    destination = deck.parent/'frozen_native_basis.op4'
    copy_result(source, destination)
    require(file_hash(source) == file_hash(destination), 'Frozen OP4 copy differs.')
    text = read_result_text(deck, encoding='ascii')
    require('UNIT=91' not in text and "ALTER 'paraml  phdh'" not in text,
            'Frozen-basis import already present or unit occupied.')
    text = "ASSIGN INPUTT4='frozen_native_basis.op4',UNIT=91,FORM=FORMATTED\n"+text
    text = text.replace('COMPILE FLUTTER SOUIN=MSCSOU NOLIST',
        "COMPILE FLUTTER SOUIN=MSCSOU NOLIST\nALTER 'paraml  phdh'\n"
        'DELETE /MHH,BHH,KHH,PHDH, $\n'
        'INPUTT4 /MHH,BHH,KHH,MSKIP1,MSKIP2/5/91/-1 $\n'
        'INPUTT4 /MSKIP3,MSKIP4,PHDH,,/3/91/0 $\n'
        'DELETE /MSKIP1,MSKIP2,MSKIP3,MSKIP4, $\n'
        "MESSAGE //'ASE FROZEN BASIS IMPORTED' $\n")
    write_result_text(deck, text, encoding='ascii')
    return dict(source=str(source), copy=str(destination), sha256=file_hash(source),
                mechanism='NATIVE_INPUTT4; records 1,2,3,8; exact frozen MHH/BHH/KHH/PHDH')


def index_and_read(directory, plan):
    directory = Path(directory).resolve()
    index = native_index(directory/'main_actuator.f06', plan, directory)
    matrices = []
    for row in index:
        path = Path(row['file'])
        header = read_result_text(path, encoding='ascii').splitlines()[0]
        require(header.count('QHH') == 1 and '3E24.17' in header,
                'Expected one 17-digit formatted QHH export.')
        # Count header records independently of the dictionary reader (duplicate names overwrite).
        headers = re.findall(r'^\s*52\s+52\s+1\s+3QHH', read_result_text(path, encoding='ascii'), re.M)
        require(len(headers) == 1, 'Duplicate QHH blocks in one OP4 export.')
        x = read_matrices(path)['QHH']
        require(x.shape == (52, 52) and np.isfinite(x).all(), 'Invalid native 52-coordinate GAF.')
        row.update(op4_matrix='QHH', op4_block_index=1, op4_header=header,
                   matrix_rows=52, matrix_columns=52)
        matrices.append(x)
    return index, np.stack(matrices)


def audit_rows(index, matrices, *, dataset):
    rows = []
    seen_paths = set()
    for i, (entry, q) in enumerate(zip(index, matrices)):
        require(entry['file'] not in seen_paths, 'Repeated OP4 file/index mapping.')
        seen_paths.add(entry['file'])
        for block, selection in BLOCKS.items():
            x = q[selection]
            previous = matrices[i-1][selection] if i else None
            row = dict(dataset=dataset, **entry, block=block,
                default_ikbar=int(np.floor(10000*entry['k_written']+.5)),
                complex_norm=float(np.linalg.norm(x)), real_norm=float(np.linalg.norm(x.real)),
                imaginary_norm=float(np.linalg.norm(x.imag)),
                imaginary_norm_over_k=float(np.linalg.norm(x.imag)/entry['k_written']),
                delta_complex_norm=float(np.linalg.norm(x-previous)) if i else None,
                exact_equal_previous=np.array_equal(x, previous) if i else None,
                file_bytes_equal_previous=entry['sha256'] == index[i-1]['sha256'] if i else None)
            for part in ('real', 'imag'):
                delta = getattr(x-previous, part) if i else None
                row.update({f'delta_{part}_norm': float(np.linalg.norm(delta)) if i else None,
                    f'delta_{part}_max': float(np.max(abs(delta))) if i else None,
                    f'{part}_exact_equal_previous': np.array_equal(getattr(x, part), getattr(previous, part)) if i else None})
            rows.append(row)
    return rows


def low_k_continuity(index, matrices):
    """A diagnostic, not a proof that every physical GAF is differentiable at zero."""
    rows = []
    for name, selection in BLOCKS.items():
        for i in range(1, len(index)):
            a, b = index[i-1]['k_written'], index[i]['k_written']
            if b > .0005:
                continue
            x, y = matrices[i-1][selection].imag/a, matrices[i][selection].imag/b
            difference = np.linalg.norm(y-x)/max(np.linalg.norm(x), np.linalg.norm(y), 1e-30)
            rows.append(dict(block=name, k_low=a, k_high=b,
                scaled_imaginary_change=float(difference),
                status='UNVERIFIED' if difference > .01 else 'PASS',
                threshold=.01, reason='Im(Q)/k continuity screen; no inferred native Q(0)'))
    return rows


def cache_rows(directory):
    text = read_result_text(directory/'main_actuator.f06', errors='replace')
    pattern = r'\^\^\^ASE CACHE\s+(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)\s+(\d+)\s*(-?\d+)\s+(TRUE|FALSE)'
    rows = [dict(counter=int(c), Mach=float(m), k=float(k), ikbar=int(key),
        qhh_presence=int(present), amp_recomputed=amp == 'TRUE')
        for c, m, k, key, present, amp in re.findall(pattern, text)]
    pattern = r'\^\^\^ASE AIC\s+([\d.E+-]+)\s+([\d.E+-]+)\s+(\d+)\s*(-?\d+)\s+(TRUE|FALSE)'
    rows += [dict(Mach=float(m), k=float(k), ikbar=int(key), aic_presence=int(present),
                  amg_recomputed=amg == 'TRUE', source='PFAERO')
             for m, k, key, present, amg in re.findall(pattern, text)]
    return rows


def plot_low_k(target, sets):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(len(BLOCKS), 3, figsize=(16, 14), constrained_layout=True)
    for label, index, q in sets:
        k = np.array([r['k_written'] for r in index]); selection = k <= .0005
        for row, (name, block) in enumerate(BLOCKS.items()):
            for col, part in enumerate(('real', 'imag')):
                values = np.linalg.norm(getattr(q[:, block[0], block[1]], part), axis=(1, 2))
                axes[row, col].semilogx(k[selection], values[selection], '.-', label=label)
                axes[row, col].set_title(f'{name} {part} Frobenius norm')
                axes[row, col].set_xlabel('k'); axes[row, col].legend(); axes[row, col].grid(True)
            im = np.linalg.norm(q[:, block[0], block[1]].imag, axis=(1, 2))
            axes[row, 2].semilogx(k[selection], (im/k)[selection], '.-', label=label)
            axes[row, 2].set_title(f'{name} ||Im Q|| / k')
            axes[row, 2].set_xlabel('k'); axes[row, 2].legend(); axes[row, 2].grid(True)
    fig.savefig(plot_path(target/'native_low_k_curves.png'), dpi=150); plt.close(fig)


def solve_copy(config, source, directory, plan, *, unique_keys, on_start=None, frozen_basis=None):
    written, manifest = prepare_deck(source, directory, plan)
    if unique_keys:
        keys = np.floor(np.asarray(written)*1e8+.5).astype(np.int64)
        require(len(set(keys)) == len(keys) and max(keys) < 2**31,
                'Diagnostic database qualifiers collide or exceed integer range.')
    add_cache_trace(directory/'main_actuator.bdf', unique_keys=unique_keys)
    if frozen_basis is not None:
        write_csv(directory/'frozen_basis_import.csv',
                  [reuse_native_basis(directory/'main_actuator.bdf', frozen_basis)])
    for path in [directory/'native_matrices.op4', directory/'solver_run.csv',
                 directory/'solver_message_audit.csv', *directory.glob('gaf_*.op4')]:
        require(not path.is_symlink() and path.resolve().parent == directory.resolve(), 'Unsafe cleanup.')
        unlink_result(path, missing_ok=True)
    write_csv(directory/'input_copy_manifest.csv', manifest)
    if on_start:
        on_start()
    try:
        result = run_nastran(directory, config, bdf_filename='main_actuator.bdf')
    except Exception as error:
        write_csv(directory/'solver_run.csv', [dict(status='FAIL', reason=str(error),
                  returncode='', has_fatal='', timed_out='')])
        write_csv(directory/'solver_message_audit.csv', [r for suffix in ('f06', 'f04', 'log')
                  if result_is_file(directory/f'main_actuator.{suffix}')
                  for r in solver_messages(directory/f'main_actuator.{suffix}')])
        raise
    write_csv(directory/'solver_run.csv', [dict(returncode=result.returncode, elapsed_seconds=result.elapsed_seconds,
        has_fatal=result.has_fatal, timed_out=result.timed_out)])
    require(result.returncode == 0 and not result.has_fatal and not result.timed_out, 'Diagnostic MSC solve failed.')
    messages = [r for suffix in ('f06', 'f04', 'log')
                for r in solver_messages(directory/f'main_actuator.{suffix}')]
    write_csv(directory/'solver_message_audit.csv', messages)
    require(all(r['status'] == 'INFO' for r in messages), 'Invalidating or unresolved solver message.')
    return index_and_read(directory, plan)


@output_entry
def run_low_k_validation(config, *, run_requested):
    original = config.output_dir_path.resolve()
    source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
    old = original/'rfa_frequency_refinement'
    target = original/'native_low_k_diagnostics'
    require(not target.is_symlink() and not source.is_relative_to(target), 'Protected output overlap.')
    target.mkdir(parents=True, exist_ok=True)
    checks, sets, calls = [], [], []
    before = {}
    def finish():
        write_csv(target/'native_low_k_validation_summary.csv', [dict(r,
            MS_FREQUENCY_MODEL_VALIDATED='FALSE', RFA_FREQUENCY_MODEL_VALIDATED='FALSE',
            ASE_STATE_SPACE_VALIDATED='FALSE') for r in checks or [dict(check='execution', status='NOT_RUN')]])
        # The MS prerequisite is never inherited from an earlier invocation.
        write_csv(target/'minimum_state_candidate_summary.csv', [dict(status='NOT_RUN',
            reason='Native low-k audit prerequisite; no unconditional Minimum-State fitting',
            MS_FREQUENCY_MODEL_VALIDATED='FALSE', ASE_STATE_SPACE_VALIDATED='FALSE')])
    with _solver_output_lock(target, 'native_low_k_validation'):
        finish()
        try:
            accepted = csv_rows(source/'stage6/ase_single_point_validation_summary.csv')
            require(accepted and all(r['ASE_SINGLE_POINT_VALIDATED'] == 'TRUE'
                    and r['status'] == 'PASS' for r in accepted),
                    'Accepted stage6 baseline is required.')
            dmap_root = Path('D:/Program Files/MSC.Software/MSC_Nastran/2024.1/msc20241/nast/del')
            evidence = []
            for name in ('pfaero.dmap', 'flutter.dmap'):
                path = dmap_root/name
                lines = read_result_text(path, encoding='ascii').splitlines()
                for i, line in enumerate(lines):
                    if 'IKBAR=NINT(10000.*KBAR)' in line:
                        evidence.append(dict(file=str(path), sha256=file_hash(path), line=i+1,
                                             native_statement=line.strip(), source='INSTALLED_MSC_2024_1'))
            require(len(evidence) == 2, 'Installed DMAP differs from the audited cache-key mechanism.')
            write_csv(target/'solver_source_audit.csv', evidence)
            old_plan = csv_rows(old/'mkaero_refinement_plan.csv')
            for row in old_plan:
                row['k_written'] = float(row['k_written'])
            index, q = index_and_read(old/'coupled', old_plan)
            require(len(index) == 36, 'Expected the immutable real 36-point baseline.')
            sets.append(('Original 36', index, q))
            rows = audit_rows(index, q, dataset='ORIGINAL_36')
            write_csv(target/'native_low_k_audit.csv', rows)
            checks.append(dict(check='original_mapping', status='PASS', reason='Unique files/counters; one QHH block/file; 17-digit OP4'))
            plan = low_k_plan([r['k_written'] for r in index])
            written, manifest = prepare_deck(old/'coupled', target/'low_probe', plan)
            write_csv(target/'low_k_probe_plan.csv', plan)
            write_csv(target/'input_copy_manifest.csv', manifest)
            if not run_requested:
                checks.append(dict(check='targeted_msc_solve', status='NOT_RUN'))
                return dict(output_dir=str(target), status='NOT_RUN', solver_invoked=False)
            probe_index, probe_q = solve_copy(config, old/'coupled', target/'low_probe', plan,
                unique_keys=False, on_start=lambda: calls.append('LOW_PROBE'),
                frozen_basis=old/'coupled/native_matrices.op4')
            traces = cache_rows(target/'low_probe')
            require(sum('amp_recomputed' in r for r in traces) == len(plan), 'Incomplete native cache trace.')
            write_csv(target/'native_cache_trace.csv', traces)
            sets.append(('Low-k probe', probe_index, probe_q))
            rows += audit_rows(probe_index, probe_q, dataset='LOW_PROBE')
            write_csv(target/'native_low_k_audit.csv', rows)
            reused = [r for r in traces if 'amp_recomputed' in r and not r['amp_recomputed']]
            require(reused, 'No cache reuse demonstrated; cannot diagnose the baseline from qualifiers alone.')
            by_counter = {r['counter']: r for r in traces if 'counter' in r}
            for i in range(1, len(probe_index)):
                if np.array_equal(probe_q[i], probe_q[i-1]):
                    a, b = by_counter[i], by_counter[i+1]
                    require(a['ikbar'] == b['ikbar'] and not b['amp_recomputed'],
                            'Identical native GAF not explained by traced cache reuse.')
            checks.append(dict(check='targeted_msc_solve', status='PASS', reason=f'{len(plan)} native points; {len(reused)} QHH cache hits'))
            checks.append(dict(check='platform_source', status='PASS', reason='NATIVE_DATABASE_QUALIFIER_COLLISION; not a physical plateau'))
            uncached_index, uncached_q = solve_copy(config, old/'coupled', target/'low_probe_uncached', plan,
                unique_keys=True, on_start=lambda: calls.append('UNCACHED_LOW_PROBE'),
                frozen_basis=old/'coupled/native_matrices.op4')
            uncached_trace = cache_rows(target/'low_probe_uncached')
            require(sum(r.get('amp_recomputed', False) for r in uncached_trace) == len(plan)
                    and sum(r.get('amg_recomputed', False) for r in uncached_trace) == len(plan),
                    'Not every uncached AIC/GAF was recomputed.')
            write_csv(target/'low_probe_uncached/native_cache_trace.csv', uncached_trace)
            write_csv(target/'low_probe_uncached/native_gaf_index.csv', uncached_index)
            sets.append(('Independent low-k points', uncached_index, uncached_q))
            rows += audit_rows(uncached_index, uncached_q, dataset='UNCACHED_LOW_PROBE')
            write_csv(target/'native_low_k_audit.csv', rows)
            continuity = low_k_continuity(uncached_index, uncached_q)
            write_csv(target/'native_low_k_continuity.csv', continuity)
            checks.append(dict(check='uncached_low_k_continuity',
                status='UNVERIFIED' if any(r['status'] != 'PASS' for r in continuity) else 'PASS',
                reason='Independent AMG/AMP; Im(Q)/k jump requires native-kernel review, not a physical-platform assumption'))
            corrected_index, corrected_q = correct_and_fit(config, old, target, old_plan, q, checks,
                on_start=lambda: calls.append('CORRECTED_36'))
            sets.append(('Corrected cache keys', corrected_index, corrected_q))
            rows += audit_rows(corrected_index, corrected_q, dataset='CORRECTED_36')
            write_csv(target/'native_low_k_audit.csv', rows)
            checks.append(dict(check='minimum_state_prerequisite', status='UNVERIFIED',
                reason='No independently confirmed physical low-k plateau; do not switch approximation family on corrupt or unresolved native data'))
        except Exception as error:
            checks.append(dict(check='execution', status='FAIL', reason=f'{type(error).__name__}: {error}'))
        finally:
            if sets:
                plot_low_k(target, sets)
            after = {p: file_hash(p) if result_is_file(p) else None for p in before}
            write_csv(target/'evidence_manifest.csv', [dict(file=str(p), sha256_before=h, sha256_after=after[p],
                status='PASS' if h == after[p] else 'FAIL') for p, h in before.items()])
            checks.append(dict(check='frozen_evidence', status='PASS' if before == after else 'FAIL',
                               reason=f'{len(before)} protected files checked'))
            finish()
            report(target, checks)
    return dict(output_dir=str(target), checks=checks, solver_invoked=bool(calls))


def correct_and_fit(config, old, target, old_plan, old_q, checks, *, on_start=None, run_solver=True):
    corrected = target/'corrected_36'
    plan = [dict(row, k_requested=row['k_written'], point_origin='ORIGINAL') for row in old_plan]
    if run_solver:
        index, q = solve_copy(config, old/'coupled', corrected/'coupled', plan,
                              unique_keys=True, on_start=on_start,
                              frozen_basis=old/'coupled/native_matrices.op4')
    else:
        require(result_is_file(corrected/'coupled/solver_run.csv'), 'Missing completed correction solve.')
        run = csv_rows(corrected/'coupled/solver_run.csv')[0]
        require(float(run['returncode']) == 0 and run['has_fatal'] == 'False'
                and run['timed_out'] == 'False', 'Correction solve not successful.')
        index, q = index_and_read(corrected/'coupled', plan)
    traces = cache_rows(corrected/'coupled')
    require(sum(r.get('amp_recomputed', False) for r in traces) == 36
            and sum(r.get('amg_recomputed', False) for r in traces) == 36,
            'Corrected GAF must be independently recomputed at every actual k.')
    write_csv(corrected/'native_cache_trace.csv', traces)
    write_csv(corrected/'native_gaf_index.csv', index)
    write_csv(corrected/'mkaero_refinement_plan.csv', plan)
    old_basis = read_matrices(old/'coupled/native_matrices.op4')
    new_basis = read_matrices(corrected/'coupled/native_matrices.op4')
    transform, alignment = physical_alignment(old_basis['PHDH'][:-2, :50], new_basis['PHDH'][:-2, :50])
    full = linalg.block_diag(transform, np.eye(2))
    q = np.einsum('ab,kbc,cd->kad', full.T, q, full)
    matrix_audit = []
    for name in ('MHH', 'BHH', 'KHH'):
        value = full.T@new_basis[name]@full
        error = np.linalg.norm(value-old_basis[name])/max(np.linalg.norm(old_basis[name]), 1e-30)
        matrix_audit.append(dict(matrix=name, rows=value.shape[0], columns=value.shape[1],
            relative_difference=float(error), threshold=1e-8,
            native_norm=float(np.linalg.norm(value)), source='FROZEN_NATIVE_INPUTT4', status='PASS' if error <= 1e-8 else 'FAIL'))
        write_csv(corrected/'frozen_matrix_consistency.csv', matrix_audit)
        require(error <= 1e-8, f'Frozen native {name} changed.')
    for name in ('D1JE', 'D2JE', 'EPHI'):
        matrix_audit.append(dict(matrix=name, rows=new_basis[name].shape[0], columns=new_basis[name].shape[1],
            exact_equal=np.array_equal(old_basis[name], new_basis[name]),
            status='PASS' if np.array_equal(old_basis[name], new_basis[name]) else 'FAIL'))
        write_csv(corrected/'frozen_matrix_consistency.csv', matrix_audit)
        require(np.array_equal(old_basis[name], new_basis[name]), f'{name} changed.')
    alignment.update(frozen_physical_basis_exact=np.array_equal(old_basis['PHDH'], new_basis['PHDH']),
        input_matrix_source=str(old/'coupled/native_matrices.op4'))
    write_csv(corrected/'modal_subspace_alignment.csv', [alignment])
    changes = []
    for i, row in enumerate(index):
        for name, selection in BLOCKS.items():
            delta = q[i][selection]-old_q[i][selection]
            changes.append(dict(k=row['k_written'], block=name,
                old_norm=float(np.linalg.norm(old_q[i][selection])), new_norm=float(np.linalg.norm(q[i][selection])),
                relative_difference=float(np.linalg.norm(delta)/max(np.linalg.norm(old_q[i][selection]), 1e-30)),
                real_difference_norm=float(np.linalg.norm(delta.real)), imaginary_difference_norm=float(np.linalg.norm(delta.imag))))
    write_csv(corrected/'native_36_correction_comparison.csv', changes)
    with np.load(locate_result(old/'native_generalized_matrices.npz')) as frozen:
        np.savez_compressed(plot_path(corrected/'native_generalized_matrices.npz'),
            **{key: frozen[key] for key in ('M_h', 'C_h', 'K_h')}, k=[r['k_written'] for r in index],
            Q_hh=q[:, :50, :50], Q_hdelta=q[:, :50, 50:51])
    checks.append(dict(check='corrected_36', status='PASS', reason='36 actual k recomputed; frozen M/C/K/downwash preserved'))
    checks.append(dict(check='minimum_state', status='NOT_RUN', reason='Original plateau was cache reuse, not physical evidence'))
    rerun_roger(config, old, corrected, checks)
    return index, q


def rerun_roger(config, old, target, checks):
    from Nastran.rfa_conversion import VariableProjection, conversion_settings, optimize_lags, residual_audit
    from Nastran.roger_rfa import evaluate
    settings = conversion_settings(config.ase_rfa_validation)
    roles = csv_rows(target/'mkaero_refinement_plan.csv')
    with np.load(locate_result(target/'native_generalized_matrices.npz')) as data:
        k = data['k']; samples = np.concatenate([data['Q_hh'], data['Q_hdelta']], axis=2)
    train = np.array([i for i, r in enumerate(roles) if r['role'] == 'TRAIN'])
    # Resolve the immutable 24-point membership from the original provenance.
    original_roles = csv_rows(old/'mkaero_refinement_plan.csv')
    old24 = np.array([i for i, r in enumerate(original_roles) if r['point_origin'] == 'ORIGINAL'])
    old_hold = np.array(settings['holdout_indices'])-1
    blind = np.array([i for i, r in enumerate(roles) if r['role'] == 'NEW_BLIND'])
    require(len(train) == 27 and len(old24) == 24 and len(blind) == 4, 'Frozen train/test roles changed.')
    projection = VariableProjection(k, samples, train, settings)
    summary, points, history = [], [], []
    fit_pass = False
    for count in (6, 8, 10, 12):
        beta, starts = optimize_lags(projection, count, k, settings)
        coeff, info = projection.fit(beta)
        prediction = evaluate(coeff, beta, 1j*k)
        gates = []
        for label, waves, x, y, selection in [
            ('TRAINING', k, samples, prediction, train),
            ('OLD_HOLDOUT', k[old24], samples[old24], prediction[old24], old_hold),
            ('NEW_BLIND', k, samples, prediction, blind)]:
            result, detail = residual_audit(waves, x, y, settings, indices=selection, label=label)
            gates += result
            summary += [dict(lag_count=count, **r, scaled_condition=max(a['scaled_condition'] for a in info)) for r in result]
            points += [dict(lag_count=count, **r) for r in detail]
        passed = all(r['status'] == 'PASS' for r in gates)
        fit_pass |= passed
        history += starts
        np.savez_compressed(plot_path(target/f'rfa_candidate_{count}.npz'), beta=beta, coefficients=coeff,
            fit_pass=passed, RFA_FREQUENCY_MODEL_VALIDATED=False, ASE_STATE_SPACE_VALIDATED=False)
        write_csv(target/'rfa_lag_order_comparison.csv', summary)
        write_csv(target/'rfa_frequency_residual.csv', points)
        write_csv(target/'rfa_optimizer_history.csv', history)
        print(f'Corrected native Roger {count}: independent fit={passed}', flush=True)
    checks.append(dict(check='corrected_roger_fit', status='PASS' if fit_pass else 'FAIL',
        reason='Native qualifier fix; original 27/5/4 split and fixed finite Roger budget'))
    # No family switch based on the invalid old plateau; a separate decision uses the corrected residuals.
    write_csv(target/'rfa_pk_closure_comparison.csv', [dict(status='NOT_RUN', reason='Independent fit prerequisite or existing closure handoff')])


def report(target, checks):
    lines = ['# MA37 原生低频 GAF 来源审计', '',
        '本轮只诊断原生频域数据；不进行控制器、ROM、SOL146、DOE或Mach扫描。', '',
        '原生QHH为52×52（50个结构模态及既有执行机构输出／命令坐标）。'
        '拟合只提取50×50结构块及50×1升降舵控制列，不把TF系数作为新增物理质量。', '',
        '| 检查 | 状态 | 证据结论 |', '|---|---|---|']
    lines += [f'| {r["check"]} | {r["status"]} | {r.get("reason", "")} |' for r in checks]
    audit_file = target/'native_low_k_audit.csv'
    if result_is_file(audit_file):
        low = [r for r in csv_rows(audit_file) if r['dataset'] == 'UNCACHED_LOW_PROBE'
               and r['block'] == 'HH' and float(r['k_written']) <= .00012]
        lines += ['', '## 独立低频重算',
            '以下范数属于原生质量归一化模态坐标，不是物理合力。新增点仅用于来源诊断，不参加Roger训练。', '',
            '| 实际BDF k | MSC打印k | HH实部范数 | HH虚部范数/k | 与前点复矩阵差范数 |',
            '|---|---|---|---|---|']
        lines += [f'| {float(r["k_written"]):.9g} | {r["k_printed"]} | '
                  f'{float(r["real_norm"]):.9g} | {float(r["imaginary_norm_over_k"]):.9g} | '
                  f'{r["delta_complex_norm"]} |' for r in low]
    continuity_file = target/'native_low_k_continuity.csv'
    if result_is_file(continuity_file):
        jumps = [r for r in csv_rows(continuity_file) if r['status'] != 'PASS']
        lines += ['', '## 缓存修复后仍未澄清的低频行为',
            '独立AMG/AMP全部重算后，以下区间仍有Im(Q)/k的显著跳变。'
            '这不是整块缓存复用；当前证据不足以区分原生内核低频近似切换与其他数值机制。'
            '不将其认定为真实物理平台，也不推定其对应某个官方阈值。', '',
            '| 子块 | 低k | 高k | 缩放虚部矩阵相对变化 |', '|---|---|---|---|']
        lines += [f'| {r["block"]} | {r["k_low"]} | {r["k_high"]} | '
                  f'{float(r["scaled_imaginary_change"]):.3%} |' for r in jumps]
    candidate_file = target/'corrected_36/rfa_lag_order_comparison.csv'
    if result_is_file(candidate_file):
        rows = csv_rows(candidate_file)
        lines += ['', '## 修正数据的Roger诊断',
            '保留原27训练／5留出／4盲检划分和6、8、10、12项有限预算。'
            '本次不依据盲检调整权重，全部明细见corrected_36目录。', '',
            '| lag项数 | 未通过指标数 |', '|---|---|']
        for count in (6, 8, 10, 12):
            selected = [r for r in rows if int(r['lag_count']) == count]
            lines.append(f'| {count} | {sum(r["status"] != "PASS" for r in selected) if selected else "NOT_RUN"} |')
        lines += ['', '部分优化达到预设预算或线搜索失败，详细终止状态见rfa_optimizer_history.csv。'
            '本轮失败只描述有限候选的实测结果，不证明Roger模型族数学上不可能拟合。', '',
            '| 12项候选子块 | 测试集 | 实部RMS | 虚部RMS |', '|---|---|---|---|']
        for phase in ('OLD_HOLDOUT', 'NEW_BLIND'):
            for block in ('HH', 'CONTROL', 'EL_CONTROL', 'EL_RB'):
                selection = {r['part']: float(r['normalized_rms']) for r in rows
                             if int(r['lag_count']) == 12 and r['phase'] == phase and r['block'] == block}
                if 'real' in selection and 'imag' in selection:
                    lines.append(f'| {block} | {phase} | {selection["real"]:.3%} | {selection["imag"]:.3%} |')
    lines += ['', '## 判定边界',
        '- 原生安装 DMAP 的 PFAERO/FLUTTER 使用 IKBAR=NINT(10000*k) 作为数据库限定键。',
        '- 低频探测保留原限定键并导出命中标志；修正副本仅将限定键细化为 NINT(1e8*k)，实际传入 AMG/AMP 的 k 不变。',
        '- 物理模型、质量和控制下洗保持冻结；修正36点使用原生INPUTT4复用冻结模态矩阵，回读结果必须通过原有严格坐标门槛。原文件不覆盖。',
        '- Cached probe仅用于确认原生缓存调用；其重提取坐标不作为新训练基准。正式修正36点及独立低频探测均使用原冻结PHDH，frozen_native_matrix_audit.csv记录逐元素一致性。',
        '- 新低频探测点不进入RFA训练。若证明原平台是缓存复用，不将其解释为真实准定常平台，不据此进入Minimum-State。',
        '- MS_FREQUENCY_MODEL_VALIDATED=FALSE；ASE_STATE_SPACE_VALIDATED=FALSE，只有后续全部闭合门禁通过才可改变。',
        '- 未澄清的低频行为必须先审查原生气动力；不得仅切换Roger/Karpel模型获取验收通过。',
        '', '![低频矩阵范数](native_low_k_curves.png)', '']
    write_result_text(target/'native_low_k_report.md', '\n'.join(lines), encoding='utf-8')
