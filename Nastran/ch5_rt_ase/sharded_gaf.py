"""Frequency-sharded 28x1 SOL 145 submission and physical-basis assembly.

Each reduced frequency in SOL 145 is mathematically independent. Sharding a
28-frequency fine-mesh ZONA51 solve into 28 single-frequency runs reuses the
existing structure, CAERO and control_downwash INCLUDE files, respects the
shared remote resource lock, avoids per-job timeouts, and projects every shard
onto the exact same 18-DOF physical modal basis.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat

from Nastran.ch5_rt_ase.aero_gaf import (
    aligned_rudder_downwash,
    exact_rigid_downwash,
    physical_gust_column,
    read_panel_geometry,
    sol145_export_text,
    static_even_limit,
)
from Nastran.ch5_rt_ase.config import CONFIG, chapter4_module, load_config, output_path, require
from Nastran.ch5_rt_ase.native_checks import mesh_comparison, validate_replay
from Nastran.ch5_rt_ase.pilot_runner import (
    CASES,
    collect_cases,
    configure_scratch,
    mass_case_control,
    upload_gaf_cases,
)
from Nastran.ch5_rt_ase.postprocess import (
    physical_sample,
    prepare_pk_replay,
    projection,
    validate_physical_gaf,
)
from Nastran.ch5_rt_ase.remote_runner import RemoteClient, submit
from Nastran.flutter_speed import written_k_values
from Nastran.pynastran_adapter import new_bulk_model, render_bulk_data_lines


def _mach_tag(mach: float) -> str:
    return str(float(mach)).replace('.', 'p')


def prepare_shards(config: dict, name: str, mach: float, subdivision: int) -> list[dict]:
    """Prepare 28 single-frequency SOL 145 shard inputs locally; no network I/O."""
    require(mach in (0.6, 1.4, 4.0), 'Only DLM/ZONA51 Mach conditions can be sharded.')
    root = Path(config['m2_output_dir'])
    parent = root / name / f'gaf_sub{subdivision}_Ma{_mach_tag(mach)}'
    plan_path = parent / 'frequency_plan.json'
    require(plan_path.is_file(), f'Missing prepared frequency plan: {plan_path}')
    require((parent / 'control_downwash.bdf').is_file(), f'Missing control_downwash.bdf in {parent}')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    written = np.asarray(written_k_values(plan['k']), dtype=float)
    require(len(written) == 28, 'Expected 28 reduced frequencies in frequency_plan.json.')
    condition = next(c for c in config['conditions'] if abs(c['mach'] - float(mach)) < 1e-9)
    cref_m = float(plan['cref_m'])
    source_case = Path(config['source_case']).parent / name
    nsm_line = mass_case_control(source_case)
    shards_root = output_path(parent.parent / f'{parent.name}_shards')
    shards_root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for idx, wave in enumerate(written, 1):
        shard_dir = output_path(shards_root / f'k{idx:02d}')
        shard_dir.mkdir(parents=True, exist_ok=True)
        parameters = new_bulk_model()
        parameters.add_eigrl(1, nd=36, norm='MASS', shfscl=8.0)
        for key, value in (('POST', -1), ('GRDPNT', 0), ('LMODES', 36), ('VREF', 1.0), ('COUPMASS', 1)):
            parameters.add_param(key, [value])
        parameters.add_param('GUSTAERO', [-1])
        parameters.add_aero(condition['speed_m_s'], cref_m, condition['rho_kg_m3'], acsid=0, sym_xz=0, sym_xy=0)
        parameters.add_mkaero1([float(mach)], [float(wave)])
        parameters.add_flfact(1, [1.0])
        parameters.add_flfact(2, [float(mach)])
        parameters.add_flfact(3, [-condition['speed_m_s']])
        flutter = parameters.add_flutter(12, 'PK', 1, 2, 3, nvalue=36, epsilon=1e-5)
        flutter.imethod = 'TCUB'
        params_text = ''.join(render_bulk_data_lines(parameters, size=16, is_double=True))
        deck = sol145_export_text(
            float(mach),
            [float(wave)],
            '../../structure.bdf',
            f'../../{parent.name}/aero.bdf',
            'flutter_parameters.bdf',
            f'../../{parent.name}/control_downwash.bdf',
        )
        deck = deck.replace('RESVEC = NO\n', 'RESVEC = NO\n' + nsm_line)
        (shard_dir / 'flutter_parameters.bdf').write_text(params_text, encoding='ascii')
        (shard_dir / 'main_sol145.bdf').write_text(deck, encoding='ascii')
        meta = dict(
            case=name,
            mach=float(mach),
            subdivision=int(subdivision),
            index=idx - 1,
            k=float(wave),
            role=str(plan['roles'][idx - 1]),
            cref_m=cref_m,
        )
        (shard_dir / 'shard_plan.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        rel = f'm2_pilot_and_inheritance/{name}/{parent.name}_shards/k{idx:02d}'
        tasks.append(dict(relative_case=rel, deck='main_sol145.bdf', required=['native_basis.op4', 'gaf_001.op4']))
    return tasks


def upload_and_submit_shards(
    config: dict,
    targets: list[tuple[str, float, int]],
    batch: str,
    *,
    run: bool = False,
    smp: int = 2,
    memory: str = '8gb',
    max_workers: int = 14,
) -> dict:
    """Prepare, upload tiny shard decks, and submit pending shards to remote worker."""
    all_tasks = []
    for name, mach, sub in targets:
        all_tasks.extend(prepare_shards(config, name, mach, sub))
    if not run:
        return dict(status='PREPARED_LOCAL_ONLY', task_count=len(all_tasks), batch=batch)
    root = Path(config['m2_output_dir'])
    client = RemoteClient(config, run=True)
    pending = []
    skipped = []
    try:
        for task in all_tasks:
            rel = task['relative_case']
            try:
                prev = client.read_json(rel + '/solver_state.json')
            except FileNotFoundError:
                prev = {}
            if prev.get('status') in ('PASS', 'RUNNING', 'QUEUED'):
                skipped.append(dict(relative_case=rel, status=prev['status']))
                continue
            local_dir = root / Path(rel).relative_to('m2_pilot_and_inheritance')
            client.mkdir(rel)
            for fname in ('flutter_parameters.bdf', 'main_sol145.bdf'):
                client.upload(local_dir / fname, rel + '/' + fname)
            pending.append(task)
    finally:
        client.close()
    if not pending:
        return dict(status='ALL_SHARDS_ALREADY_ACTIVE_OR_PASS', skipped=len(skipped), submitted=0, batch=batch)
    cfg_run = dict(config, remote=dict(config['remote'], memory_per_job=memory, max_workers=max_workers))
    receipt = submit(cfg_run, pending, batch=batch, run=True, smp=smp)
    receipt.update(submitted=len(pending), skipped=len(skipped))
    return receipt


def assemble_shards(config: dict, name: str, mach: float, subdivision: int) -> dict:
    """Project 28 completed local shards onto the exact 18-DOF physical GAF package."""
    root = Path(config['m2_output_dir'])
    parent = root / name / f'gaf_sub{subdivision}_Ma{_mach_tag(mach)}'
    shards_root = parent.parent / f'{parent.name}_shards'
    plan = json.loads((parent / 'frequency_plan.json').read_text(encoding='utf-8'))
    written = np.asarray(written_k_values(plan['k']), dtype=float)
    roles = np.asarray(plan['roles'])
    cref_m = float(plan['cref_m'])
    source = Path(config['source_case']).parent / name
    if (root / name / f'aero_sub{subdivision}/aero_geometry_cache.npz').is_file():
        source = root / name
    geometry = read_panel_geometry(dict(config, source_case=str(source)), subdivision)
    points = geometry['points_dlm'] if float(mach) == 0.6 else geometry['points_zona51']
    method = 'dlm' if float(mach) == 0.6 else 'z51'
    cg = loadmat(root / name / 'results_analysis/modal_basis.mat')['cg_basic_m'].ravel()
    read_op4 = chapter4_module(config, 'ch4_aero_static').read_op4_numpy
    audit_path = source / f'aero_sub{subdivision}/aligned_geometry_validation.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else None
    x_ref = float(config['gust']['x_ref_basic_m'])

    q = np.zeros((28, 18, 22), dtype=complex)
    actual_k = np.zeros(28, dtype=float)
    controls_error = []
    rigid_wash_errors = []
    training_panels = {}
    m_ref = None
    k_ref = None
    max_m_diff = 0.0
    max_k_diff = 0.0
    started_epochs = []
    finished_epochs = []

    for idx in range(28):
        shard_dir = shards_root / f'k{idx + 1:02d}'
        state_path = shard_dir / 'solver_state.json'
        require(state_path.is_file(), f'Missing shard solver_state.json: {shard_dir}')
        st = json.loads(state_path.read_text(encoding='utf-8'))
        require(st.get('status') == 'PASS', f'Shard {shard_dir.name} is not PASS ({st.get("status")}).')
        started_epochs.append(float(st.get('started_epoch', 0.0)))
        finished_epochs.append(float(st.get('finished_epoch', 0.0)))

        text = (shard_dir / 'main_sol145.f06').read_text(errors='replace')
        trace = re.findall(r'\^\^\^CH5 QHH QHJ\s+(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)', text)
        require(len(trace) == 1, f'Expected single trace in {shard_dir.name}, found {len(trace)}.')
        counter, _, k_str = trace[0]
        wave = float(k_str)
        require(abs(wave / written[idx] - 1.0) < 1e-6, f'Shard {shard_dir.name} frequency mismatch: {wave} vs {written[idx]}.')
        wave = float(written[idx])

        proj = projection(config, name, shard_dir)
        if m_ref is None:
            m_ref, k_ref = proj['M_phys'], proj['K_phys_E0']
        else:
            max_m_diff = max(max_m_diff, float(np.linalg.norm(proj['M_phys'] - m_ref) / np.linalg.norm(m_ref)))
            max_k_diff = max(max_k_diff, float(np.linalg.norm(proj['K_phys_E0'] - k_ref) / np.linalg.norm(k_ref)))

        matrices = read_op4(shard_dir / f'gaf_{int(counter):03d}.op4')
        structural, panel = physical_sample(matrices['QHH'], matrices['QHJ'], proj['transform'], proj['control'])
        exact = panel @ exact_rigid_downwash(points, geometry['normals'], cg, cref_m, wave)
        rigid_err = float(np.linalg.norm(exact - structural[:, :6]) / max(np.linalg.norm(exact), 1e-30))
        require(rigid_err < 1e-6, f'Shard {shard_dir.name} rigid wash mismatch: {rigid_err:.3e}.')
        rigid_wash_errors.append(rigid_err)
        structural[:, :6] = exact
        gust = physical_gust_column(panel, points, geometry['normals'], wave, cref_m, x_ref)
        q[idx, :, :21] = structural
        q[idx, :, 21:] = gust
        if roles[idx] == 'train':
            training_panels[idx] = panel
        actual_k[idx] = wave
        independent = panel @ (geometry['D1JE_' + method] + 1j * wave * geometry['D2JE_' + method])
        controls_error.append(float(np.linalg.norm(independent - structural[:, 18:]) / max(np.linalg.norm(structural[:, 18:]), 1e-30)))
        if audit is not None:
            d1, d2 = aligned_rudder_downwash(
                points,
                geometry['normals'],
                geometry['components'],
                cref_m,
                audit['hinge_origin_right_basic_m'],
                audit['hinge_axis_right_basic'],
                geometry['D1JE_' + method],
                geometry['D2JE_' + method],
            )
            q[idx, :, 18:21] = panel @ (d1 + 1j * wave * d2)

    require(max_m_diff < 1e-6 and max_k_diff < 1e-6, f'Physical mass/stiffness drifted across shards: {max_m_diff:.3e}, {max_k_diff:.3e}')
    zero = static_even_limit(actual_k[:3], q[:3])
    derivative = np.linalg.lstsq(
        np.c_[np.ones(3), actual_k[:3] ** 2 / actual_k[2] ** 2],
        (q[:3].imag / actual_k[:3, None, None]).reshape(3, -1),
        rcond=None,
    )[0][0].reshape(18, 22)
    np.savez_compressed(
        parent / 'physical_gaf.npz',
        k=actual_k,
        Q=q,
        Q0=zero,
        derivative_zero=derivative,
        roles=roles,
        M_phys=m_ref,
        K_phys_E0=k_ref,
        cref_m=cref_m,
        mach=float(mach),
        control_identity_error=max(controls_error),
        rigid_downwash_projection_relative_error=max(rigid_wash_errors),
        x_ref_basic_m=x_ref,
        earliest_panel_x_basic_m=float(points[:, 0].min()),
        is_causal_gust_reference=bool(points[:, 0].min() >= x_ref),
    )
    indices = sorted(training_panels)
    kernel = CubicSpline(actual_k[indices], np.array([training_panels[i] for i in indices]))
    dense_k = np.linspace(1e-4, actual_k.max(), 241)
    dense_gust = np.array([physical_gust_column(kernel(w), points, geometry['normals'], w, cref_m, x_ref) for w in dense_k])
    np.savez_compressed(
        parent / 'gust_training_kernel.npz',
        k=dense_k,
        Q=dense_gust,
        Q0=zero[:, -1:],
        native_training_indices=indices,
        source='Training QHJ only (28x1 sharded native); exact panel convection phase',
    )
    val = validate_physical_gaf(parent)
    assembled_state = dict(
        status='PASS',
        relative_case=f'm2_pilot_and_inheritance/{name}/{parent.name}',
        mode='FREQUENCY_SHARDED_28x1',
        shard_count=28,
        started_epoch=max(started_epochs) if started_epochs else time.time(),
        finished_epoch=max(finished_epochs) if finished_epochs else time.time(),
        max_mass_projection_diff=max_m_diff,
        max_stiffness_projection_diff=max_k_diff,
    )
    (parent / 'solver_state.json').write_text(json.dumps(assembled_state, indent=2) + '\n', encoding='utf-8')
    (parent / 'sharded_assembly_audit.json').write_text(
        json.dumps(dict(**assembled_state, validation=val), indent=2) + '\n', encoding='utf-8'
    )
    return dict(**assembled_state, validation=val)


def collect_shards(config: dict, targets: list[tuple[str, float, int]], *, run: bool = False) -> dict:
    """Download completed remote shards, assemble complete cases, and advance PKS."""
    require(run, 'Collecting remote shards requires --run.')
    root = Path(config['m2_output_dir'])
    summary = []
    client = RemoteClient(config, run=True)
    try:
        for name, mach, sub in targets:
            leaf = f'gaf_sub{sub}_Ma{_mach_tag(mach)}'
            parent = root / name / leaf
            shards_root = parent.parent / f'{leaf}_shards'
            counts = {'PASS': 0, 'RUNNING': 0, 'QUEUED': 0, 'FAIL': 0, 'TIMEOUT': 0, 'MISSING': 0}
            for idx in range(1, 29):
                rel = f'm2_pilot_and_inheritance/{name}/{leaf}_shards/k{idx:02d}'
                local_dir = shards_root / f'k{idx:02d}'
                local_dir.mkdir(parents=True, exist_ok=True)
                local_state = local_dir / 'solver_state.json'
                if local_state.is_file():
                    prev = json.loads(local_state.read_text(encoding='utf-8'))
                    if prev.get('status') == 'PASS' and all((local_dir / f).is_file() for f in ('native_basis.op4', 'gaf_001.op4', 'main_sol145.f06')):
                        counts['PASS'] += 1
                        continue
                try:
                    st = client.read_json(rel + '/solver_state.json')
                except FileNotFoundError:
                    counts['MISSING'] += 1
                    continue
                status = st.get('status', 'MISSING')
                counts[status] = counts.get(status, 0) + 1
                if status == 'PASS':
                    for fname in ('main_sol145.f06', 'native_basis.op4', 'gaf_001.op4'):
                        client.download(rel + '/' + fname, local_dir / fname)
                    local_state.write_text(json.dumps(st, indent=2) + '\n', encoding='utf-8')
            row = dict(case=name, condition=leaf, counts=counts, assembled=False, pk='PENDING_GAF')
            if counts['PASS'] == 28:
                if not (parent / 'sharded_assembly_audit.json').is_file():
                    assemble_shards(config, name, mach, sub)
                    print('SHARDED_ASSEMBLED', f'{name}/{leaf}', flush=True)
                row['assembled'] = True
                pk_leaf = leaf.replace('gaf_', 'pk_sweep_', 1)
                pk_rel = f'm2_pilot_and_inheritance/{name}/{pk_leaf}'
                gaf_state = json.loads((parent / 'solver_state.json').read_text(encoding='utf-8'))
                try:
                    pk_prev = client.read_json(pk_rel + '/solver_state.json')
                except FileNotFoundError:
                    pk_prev = {}
                if pk_prev.get('status') == 'PASS' and pk_prev.get('started_epoch', 0) >= gaf_state.get('started_epoch', 0):
                    pk_local = parent.parent / pk_leaf
                    if not (pk_local / 'native_PK_validation.json').is_file():
                        for fname in ('main_sol145.f06', 'main_sol145.op2', 'solver_state.json'):
                            client.download(pk_rel + '/' + fname, pk_local / fname)
                        validate_replay(config, pk_local)
                    row['pk'] = json.loads((pk_local / 'native_PK_validation.json').read_text(encoding='utf-8'))['status']
                elif pk_prev.get('status') in ('QUEUED', 'RUNNING'):
                    row['pk'] = pk_prev['status']
                else:
                    pk = prepare_pk_replay(config, name, mach, sub, 'PKS')
                    pk_local = parent.parent / pk_leaf
                    upload_gaf_cases(config, [pk])
                    for op4 in pk_local.glob('*_replay.op4'):
                        client.upload(op4, pk_rel + '/' + op4.name)
                    submit(config, [pk], batch=f'round3_sharded_{name}_{pk_leaf}', run=True, smp=1)
                    row['pk'] = 'SUBMITTED'
                    print('PK_SUBMITTED', pk_rel, flush=True)
            summary.append(row)
    finally:
        client.close()
    return dict(targets=summary, all_complete=all(r['assembled'] and r['pk'] == 'PASS' for r in summary))


def _parse_targets(spec_list: list[str]) -> list[tuple[str, float, int]]:
    out = []
    for item in spec_list:
        parts = item.split(':')
        require(len(parts) == 3, f'Target must be CASE:MACH:SUB, got {item}')
        name, mach_s, sub_s = parts
        require(name in CASES, f'Unknown case {name}')
        out.append((name, float(mach_s), int(sub_s)))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--stage', choices=['prepare', 'submit', 'collect', 'assemble', 'watch'], required=True)
    parser.add_argument('--target', action='append', required=True, help='CASE:MACH:SUB, e.g. M00_ref_S:1.4:6')
    parser.add_argument('--batch', default='sharded_ma1p4')
    parser.add_argument('--smp', type=int, default=2)
    parser.add_argument('--memory', default='8gb')
    parser.add_argument('--max-workers', type=int, default=14)
    parser.add_argument('--poll-seconds', type=int, default=180)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    configure_scratch(config)
    targets = _parse_targets(args.target)

    if args.stage == 'prepare':
        res = {f'{n}:Ma{m}:sub{s}': len(prepare_shards(config, n, m, s)) for n, m, s in targets}
        print(json.dumps(res, indent=2))
        return 0
    if args.stage == 'submit':
        res = upload_and_submit_shards(
            config, targets, args.batch, run=args.run, smp=args.smp, memory=args.memory, max_workers=args.max_workers
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.stage == 'assemble':
        res = [assemble_shards(config, n, m, s) for n, m, s in targets]
        print(json.dumps(res, indent=2))
        return 0
    if args.stage == 'collect':
        res = collect_shards(config, targets, run=args.run)
        print(json.dumps(res, indent=2))
        return 0 if res['all_complete'] else 2
    # watch mode: also checks round3_native non-sharded in-flight cases and mesh_comparison!
    require(args.run and args.poll_seconds >= 60, 'watch requires --run and --poll-seconds >= 60')
    root = Path(config['m2_output_dir'])
    while True:
        res_s = collect_shards(config, targets, run=True)
        mesh_ok = False
        if all((root / 'M00_ref_S' / f'pk_sweep_sub{s}_Ma{_mach_tag(m)}' / 'native_PK_validation.json').is_file()
               for s in (6, 7) for m in (0.6, 1.4, 4.0)):
            vals = [mesh_comparison(config, m, (6, 7)) for m in (0.6, 1.4, 4.0)]
            mesh_doc = dict(levels=[6, 7], conditions=vals)
            mesh_doc['pass'] = all(v['status'] == 'PASS' for v in vals)
            (root / 'results_analysis/round3_mesh_validation.json').write_text(
                json.dumps(mesh_doc, indent=2) + '\n', encoding='utf-8'
            )
            mesh_ok = mesh_doc['pass']
        print(json.dumps(dict(sharded=res_s, mesh_pass=mesh_ok)), flush=True)
        if res_s['all_complete']:
            return 0
        if any(r['counts'].get('FAIL', 0) > 0 or r['counts'].get('TIMEOUT', 0) > 0 for r in res_s['targets']):
            return 2
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
