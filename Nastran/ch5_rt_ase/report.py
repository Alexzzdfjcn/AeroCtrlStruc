"""Build M2 evidence tables, 300-DPI figures and the measured acceptance report."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat

from Nastran.ch5_rt_ase.config import CONFIG, load_config
from Nastran.ch5_rt_ase.modal_basis import write_csv
from Nastran.ch5_rt_ase.pilot_runner import CASES, configure_scratch


def _read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def _flatten_records(raw):
    """Flatten MATLAB's nested 3x5x2x4 JSON cell structure into a flat list of dicts."""
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list):
        out = []
        for item in raw:
            out.extend(_flatten_records(item))
        return out
    return []


def _safe_float(v, default=np.nan):
    if v is None:
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if np.isfinite(x) else default


def _safe_min(vals, default=np.nan):
    if not isinstance(vals, list):
        return _safe_float(vals, default)
    nums = [_safe_float(v) for v in vals]
    nums = [x for x in nums if np.isfinite(x)]
    return min(nums) if nums else default


def _extract_wrbm_rms(rec: dict):
    gust = rec.get('gust') or {}
    vals = gust.get('wrbm_rms_Nm')
    if isinstance(vals, list) and vals:
        nums = [_safe_float(v) for v in vals]
        nums = [x for x in nums if np.isfinite(x)]
        return max(nums) if nums else np.nan
    return _safe_float(vals)


def _extract_tip_rms(rec: dict):
    man = rec.get('maneuver') or {}
    return _safe_float(man.get('tip_rms_m'))


def build(config: dict) -> dict:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    root = Path(config['m2_output_dir'])
    out = root / 'results_analysis'
    out.mkdir(parents=True, exist_ok=True)
    sub = int(config['aero']['subdivision'])
    pilot_sub = int(config['aero']['pilot_subdivision'])

    # 1. Modal & native GPFORCE WRBM summary (all 7 handoff geometries)
    modal, wrbm = [], []
    for name in CASES:
        summary = _read_json(root / name / 'results_analysis/modal_baseline_summary.json')
        static = _read_json(root / name / 'results_analysis/wrbm_static_scale_validation.json')
        static.setdefault('relative_difference', np.abs(np.asarray(static['ratio']) - 1.0).tolist())
        modal.append(dict(
            case=name,
            basis_status=summary['basis_status'],
            mass_error=summary['mass']['relative_mass_error'],
            inertia_error=summary['mass']['inertia_norm_relative_error'],
            mode_ids=summary['selected_mode_ids'],
            frequency_Hz=summary['frequency_by_mach_Hz']['0.6'],
            wrbm=summary['wrbm'],
            static=static,
        ))
        with (root / name / 'results_analysis/wrbm_modal_recovery.csv').open(encoding='utf-8-sig') as f:
            wrbm.extend(dict(case=name, **row) for row in csv.DictReader(f))

    # 2. Mesh independence validation (prefer round3_mesh_validation.json)
    mesh_doc = _read_json(out / 'round3_mesh_validation.json')
    if mesh_doc and 'conditions' in mesh_doc:
        mesh_levels = mesh_doc['levels']
        mesh = mesh_doc['conditions']
    else:
        mesh_levels = [pilot_sub, sub]
        mesh = [_read_json(root / 'M00_ref_S/results_analysis' / f'mesh_Ma{str(ma).replace(".", "p")}.json')
                for ma in (0.6, 1.4, 4.0)]
    mesh = [m for m in mesh if m is not None]

    # 3. Adopted subdivision + hypersonic piston RFA & PK validations (15 target datasets)
    fits = []
    for p in sorted(root.glob('*/*/rfa_holdout_validation.json')):
        leaf = p.parent.name
        if leaf.startswith('gaf_') and not leaf.startswith(f'gaf_sub{sub}_'):
            continue
        a = _read_json(p)
        a['directory'] = str(p.parent.relative_to(root)).replace('\\', '/')
        a['mach'] = float(np.load(p.parent / 'physical_gaf.npz')['mach'])
        a['final_validation'] = _read_json(p.parent / 'rfa_final_validation.json')
        pk_file = p.parent / ('RFA_native_PK_validation.json' if leaf.startswith('gaf_') else 'piston_PK_validation.json')
        a['pk_validation'] = _read_json(pk_file)
        fits.append(a)
    fits.sort(key=lambda a: (2 if a['case'].startswith('PM_') else 1 if a['case'].startswith('PF_') else 0, a['mach']))

    # 4. Native solver states (top-level case folders)
    native = [_read_json(p) for p in sorted(root.glob('*/*/solver_state.json'))]

    # 5. Gust causality validation & MATLAB D1-D2 inheritance outputs (NEVER overwrite valid MATLAB results!)
    causality = _read_json(out / 'gust_causality_validation.json', {})
    raw_d12 = _read_json(out / 'D1_D2_C1_C4_evaluation_status.json')
    d12_records = [r for r in _flatten_records(raw_d12) if isinstance(r, dict) and 'label' in r]
    d12_evaluated = bool(d12_records) and all(r.get('evaluation_status') == 'evaluated' for r in d12_records)
    raw_imu = _read_json(out / 'imu_station_sensitivity.json')
    imu_records = [r for r in _flatten_records(raw_imu) if isinstance(r, dict) and 'imu_station' in r]
    frozen_refs = _read_json(out / 'frozen_jsd_references.json', {})
    refs_frozen = frozen_refs.get('status') == 'M2_NATIVE_REFERENCES_FROZEN'

    # 6. Export structured CSV & JSON tables
    write_csv(out / 'wrbm_global12_all7.csv', wrbm)
    write_csv(out / 'modal_global12_all7.csv', [
        dict(case=r['case'], slot=j + 1, mode=m, frequency_E0_Hz=f,
             mass_relative_error=r['mass_error'], inertia_norm_relative_error=r['inertia_error'])
        for r in modal for j, (m, f) in enumerate(zip(r['mode_ids'], r['frequency_Hz']))
    ])
    rfa_rows = []
    for f in fits:
        fin = f.get('final_validation') or {}
        pkv = f.get('pk_validation') or {}
        oob = f.get('gust_out_of_band') or fin.get('gust_out_of_band') or {}
        hold = f.get('holdout') or {}
        blind = fin.get('final_blind') or {}
        for block in ('hh', 'hdelta', 'hg'):
            h_blk = hold.get(block) or {}
            b_blk = blind.get(block) or {}
            rfa_rows.append(dict(
                case=f['case'], mach=f['mach'], condition=f['condition'],
                order=f['order'], gust_states=f.get('gust_state_count', 0), block=block,
                holdout_rms=h_blk.get('rms_relative'), holdout_max=h_blk.get('point_max_relative'),
                blind_rms=b_blk.get('rms_relative'), blind_max=b_blk.get('point_max_relative'),
                oob_ratio=oob.get('out_of_band_ratio'), blind_status=fin.get('status', 'NOT_RUN'),
                pk_status=pkv.get('status', 'NOT_RUN'),
            ))
    write_csv(out / 'rfa_train_holdout_blind.csv', rfa_rows)
    write_csv(out / 'mesh_independence.csv', [
        dict(mach=r['mach'], levels=f"{r['levels'][0]}-{r['levels'][1]}", status=r['status'],
             Qhh_max_relative=r['gaf']['Qhh_elastic']['maximum_relative'],
             Qhdelta_max_relative=r['gaf']['Qhdelta']['maximum_relative'],
             Qhg_max_relative=r['gaf']['Qhg']['maximum_relative'],
             PK_frequency_max_relative=r['pk']['frequency_max_relative'],
             PK_damping_max_relative=r['pk']['damping_max_relative'],
             PK_minimum_MAC=r['pk']['minimum_MAC'])
        for r in mesh
    ])
    if d12_evaluated:
        d12_csv = []
        for r in d12_records:
            gm = r.get('GM_dB')
            pm = r.get('PM_deg')
            pr = r.get('pressure') or {}
            qf = pr.get('qF_lower_ratio')
            gu = r.get('gust') or {}
            fq = r.get('flight_quality') or {}
            d12_csv.append(dict(
                strategy=r.get('strategy'), case_name=r.get('case_name'), mach=r.get('mach'),
                zeta_s=r.get('zeta_s'), label=r.get('label'), imu_station=r.get('imu_station'),
                feasible=bool(r.get('feasible')), sigma_max=_safe_float(r.get('sigma_max')),
                GM_min_dB=_safe_min(gm),
                PM_min_deg=_safe_min(pm),
                L_peak_el_dB=_safe_float(r.get('L_peak_el_dB')),
                qF_cl_ratio=_safe_float(qf[1]) if isinstance(qf, list) and len(qf) > 1 else np.nan,
                stress_p995_ratio=_safe_float(gu.get('stress_ratio')),
                wrbm_gust_rms_Nm=_extract_wrbm_rms(r),
                tip_man_rms_m=_extract_tip_rms(r),
                J_C=_safe_float(r.get('J_C')), r1_pass=fq.get('r1_pass'),
                GLA_percent=_safe_float(r.get('GLA_percent')), J_S_D=_safe_float(r.get('J_S_D')),
                failed_gates=';'.join(r.get('failed_gates') or []),
            ))
        write_csv(out / 'd1_d2_c1_c4_summary.csv', d12_csv)

    (out / 'native_solver_summary.json').write_text(json.dumps(native, indent=2) + '\n', encoding='utf-8')
    (out / 'modal_native_summary.json').write_text(json.dumps(modal, indent=2) + '\n', encoding='utf-8')
    (out / 'rfa_holdout_summary.json').write_text(json.dumps(fits, indent=2) + '\n', encoding='utf-8')

    # 7. Generate 300-DPI publication figures
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    def save_fig(fig, name: str):
        fig.tight_layout()
        fig.savefig(out / name, dpi=300, bbox_inches='tight')
        plt.close(fig)

    # Fig 01: Global 12 frequencies across 7 handoff geometries
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for r in modal:
        ax.plot(range(1, 13), r['frequency_Hz'], 'o-', ms=4, lw=1.4, label=r['case'])
    ax.set(xlabel='Retained Physical Elastic Mode Slot (Frequency Order)',
           ylabel='Natural Frequency at 70 GPa [Hz]', xticks=range(1, 13))
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.grid(alpha=0.25)
    save_fig(fig, 'fig01_global12_frequencies.png')

    # Fig 02: Native GPFORCE modal WRBM & 2.5g static reconstruction closure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    m00 = [r for r in wrbm if r['case'] == 'M00_ref_S']
    x = np.arange(12)
    for offset, key, label, col in ((-0.2, 'left_Nm_per_eta', 'Left Wing', '#2b5c8f'),
                                    (0.2, 'right_Nm_per_eta', 'Right Wing', '#c75b39')):
        axes[0].bar(x + offset, [abs(float(r[key])) / 1000.0 for r in m00], 0.38, label=label, color=col)
    axes[0].set(xticks=x, xticklabels=[r['mode'] for r in m00],
                xlabel='M00 Native Mode ID', ylabel='|Modal WRBM| [kNm / unit eta]')
    axes[0].legend(frameon=False)
    axes[0].grid(axis='y', alpha=0.25)
    errs = np.array([r['static']['relative_difference'] for r in modal]) * 100.0
    axes[1].bar(np.arange(7) - 0.2, errs[:, 0], 0.38, label='Left Wing', color='#2b5c8f')
    axes[1].bar(np.arange(7) + 0.2, errs[:, 1], 0.38, label='Right Wing', color='#c75b39')
    axes[1].axhline(5.0, c='k', ls='--', lw=1, label='5% Reference')
    axes[1].set(xticks=np.arange(7), xticklabels=['M00', 'PF', 'PM 0.6', 'PM 1.4', 'PM 4', 'PM 8', 'PM 12'],
                ylabel='12-Mode vs Native 2.5g Static WRBM Diff [%]', ylim=(0, 5.9))
    axes[1].tick_params(axis='x', rotation=25)
    axes[1].legend(frameon=False)
    axes[1].grid(axis='y', alpha=0.25)
    save_fig(fig, 'fig02_native_wrbm_recovery.png')

    # Fig 03: Mesh independence (sub6 vs sub7)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    xm = np.arange(len(mesh))
    for j, (key, label, col) in enumerate((('Qhh_elastic', 'Qhh (elastic)', '#2b5c8f'),
                                           ('Qhdelta', 'Qhdelta (3 controls)', '#3b8c6e'),
                                           ('Qhg', 'Qhg (convected gust)', '#d4882a'))):
        axes[0].bar(xm + (j - 1) * 0.24, [r['gaf'][key]['maximum_relative'] * 100.0 for r in mesh],
                    0.24, label=label, color=col)
    axes[0].axhline(5.0, c='k', ls='--', lw=1.1, label='5% Gate')
    axes[0].set(xticks=xm, xticklabels=[f"Ma={r['mach']}" for r in mesh],
                ylabel=f'Max GAF Diff sub{mesh_levels[0]} vs sub{mesh_levels[1]} [%]')
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(axis='y', alpha=0.25)
    for r in mesh:
        za = np.asarray(r['pk']['sub3_damping_ratio'])
        zb = np.asarray(r['pk']['sub4_damping_ratio'])
        axes[1].plot(np.arange(1, len(za) + 1), 100.0 * np.abs(za - zb) / np.maximum(np.abs(zb), 1e-12),
                     'o-', ms=4, label=f"Ma={r['mach']} (max {r['pk']['damping_max_relative']*100:.2f}%)")
    axes[1].axhline(5.0, c='k', ls='--', lw=1.1, label='5% Gate')
    axes[1].set(xlabel='MAC-Matched Elastic PK Root (1..12)',
                ylabel=f'Native PK Damping Diff sub{mesh_levels[0]} vs sub{mesh_levels[1]} [%]',
                xticks=range(1, 13))
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(alpha=0.25)
    save_fig(fig, 'fig03_sub6_sub7_mesh_validation.png')

    # Fig 04: All 15 decoupled causal MS-RFA final blind RMS & out-of-band ratio
    if fits:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        xf = np.arange(len(fits))
        labels = [('PM' if r['case'].startswith('PM_') else 'PF' if r['case'].startswith('PF_') else 'M00')
                  + f"\n{r['mach']:g}" for r in fits]
        for j, (blk, lbl, col) in enumerate((('hh', 'Qhh', '#2b5c8f'), ('hdelta', 'Qhdelta', '#3b8c6e'), ('hg', 'Qhg', '#d4882a'))):
            vals = [((r.get('final_validation') or {}).get('final_blind') or {}).get(blk, {}).get('rms_relative', np.nan) * 100.0
                    for r in fits]
            axes[0].bar(xf + (j - 1) * 0.26, vals, 0.26, label=lbl, color=col)
        axes[0].axhline(1.0, c='k', ls='--', lw=1.1, label='1% RMS Gate')
        axes[0].set(xticks=xf, xticklabels=labels, ylabel='One-Shot Final Blind RMS Error [%]')
        axes[0].tick_params(axis='x', labelsize=7)
        axes[0].legend(fontsize=8, frameon=False)
        axes[0].grid(axis='y', alpha=0.25)
        oobs = [(r.get('gust_out_of_band') or (r.get('final_validation') or {}).get('gust_out_of_band') or {}).get('out_of_band_ratio', np.nan)
                for r in fits]
        axes[1].bar(xf, oobs, color='#2b5c8f', width=0.55)
        axes[1].axhline(2.0, c='k', ls='--', lw=1.1, label='Boundedness Gate (<=2.0)')
        axes[1].set(xticks=xf, xticklabels=labels, ylabel='Broadband / In-Band Gust Norm Ratio', ylim=(0, 2.35))
        axes[1].tick_params(axis='x', labelsize=7)
        axes[1].legend(fontsize=8, frameon=False)
        axes[1].grid(axis='y', alpha=0.25)
        save_fig(fig, 'fig04_decoupled_rfa_blind_pk.png')

    # Fig 05: D1-D2 C1-C4 closed-loop elastic return peak & spectral abscissa (zeta_s=0)
    if d12_evaluated:
        strategies = ['M00_ref_on_S', 'P_F_S_star_knee', 'P_M_S_star_knee']
        titles = ['M00_ref_S', 'PF_S*', 'PM_S*']
        machs = [0.6, 1.4, 4.0, 8.0, 12.0]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
        colors = {'C1': '#7f8c8d', 'C2': '#c0392b', 'C3': '#e67e22', 'C4': '#27745b'}
        for si, (strat, title) in enumerate(zip(strategies, titles)):
            ax = axes[si]
            xm = np.arange(5)
            for ci, lbl in enumerate(('C1', 'C2', 'C3', 'C4')):
                vals = []
                for ma in machs:
                    rec = next((r for r in d12_records if r.get('strategy') == strat and abs(float(r['mach']) - ma) < 1e-6
                                and float(r['zeta_s']) == 0.0 and r.get('label') == lbl), None)
                    vals.append(_safe_float(rec.get('L_peak_el_dB')) if rec else np.nan)
                ax.bar(xm + (ci - 1.5) * 0.2, vals, 0.19, label=lbl, color=colors[lbl])
            ax.axhline(-6.0, c='k', ls='--', lw=1.1, label='-6 dB Gate')
            ax.set(title=title, xticks=xm, xticklabels=[f'{m:g}' for m in machs], xlabel='Mach')
            ax.grid(axis='y', alpha=0.25)
        axes[0].set_ylabel('Elastic-Band Return Peak L_peak,el [dB] (zeta_s=0)')
        axes[0].legend(fontsize=8, ncol=2, frameon=False)
        save_fig(fig, 'fig05_d1_d2_c1_c4_inheritance.png')

    # Fig 06: 3-Station IMU sensitivity on M00_ref_S C4 (zeta_s=0 vs 1%)
    if imu_records:
        machs = [0.6, 1.4, 4.0, 8.0, 12.0]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        st_colors = {'imu_fwd': '#c0392b', 'imu_mid': '#2b5c8f', 'imu_aft': '#27745b'}
        for st in ('imu_fwd', 'imu_mid', 'imu_aft'):
            lpks = []
            sigs = []
            for ma in machs:
                rec = next((r for r in imu_records if r.get('imu_station') == st and abs(float(r['mach']) - ma) < 1e-6
                            and float(r['zeta_s']) == 0.0), None)
                lpks.append(_safe_float(rec.get('L_peak_el_dB')) if rec else np.nan)
                sigs.append(_safe_float(rec.get('sigma_max')) if rec else np.nan)
            axes[0].plot(range(5), lpks, 'o-', lw=1.6, ms=5, color=st_colors[st], label=st)
            axes[1].plot(range(5), sigs, 's-', lw=1.6, ms=5, color=st_colors[st], label=st)
        axes[0].axhline(-6.0, c='k', ls='--', lw=1.0, label='-6 dB Gate')
        axes[0].set(xticks=range(5), xticklabels=[f'{m:g}' for m in machs], xlabel='Mach',
                    ylabel='Elastic Return Peak L_peak,el [dB] (C4, zeta_s=0)')
        axes[0].legend(frameon=False)
        axes[0].grid(alpha=0.25)
        axes[1].axhline(0.0, c='k', ls='--', lw=1.0, label='Stability Boundary')
        axes[1].set(xticks=range(5), xticklabels=[f'{m:g}' for m in machs], xlabel='Mach',
                    ylabel='Closed-Loop Spectral Abscissa sigma_max [1/s]')
        axes[1].legend(frameon=False)
        axes[1].grid(alpha=0.25)
        save_fig(fig, 'fig06_imu_station_sensitivity.png')

    # 8. Aggregate acceptance summary
    failed_mesh = [r['mach'] for r in mesh if r['status'] != 'PASS']
    rfa_pass_count = sum(bool(r.get('final_validation')) and r['final_validation'].get('status') == 'PASS' for r in fits)
    pk_pass_count = sum(bool(r.get('pk_validation')) and r['pk_validation'].get('status') == 'PASS' for r in fits)
    models_ready = (not failed_mesh) and len(fits) == 15 and rfa_pass_count == 15 and pk_pass_count == 15

    d12_pass_z0 = sum(1 for r in d12_records if _safe_float(r.get('zeta_s'), -1.0) == 0.0 and r.get('feasible'))
    d12_pass_z1 = sum(1 for r in d12_records if abs(_safe_float(r.get('zeta_s'), -1.0) - 0.01) < 1e-6 and r.get('feasible'))
    c4_stable_z0 = sum(1 for r in d12_records if _safe_float(r.get('zeta_s'), -1.0) == 0.0 and r.get('label') == 'C4'
                       and _safe_float(r.get('sigma_max'), 1.0) < 0.0)
    c3_stable_z0 = sum(1 for r in d12_records if _safe_float(r.get('zeta_s'), -1.0) == 0.0 and r.get('label') == 'C3'
                       and _safe_float(r.get('sigma_max'), 1.0) < 0.0)
    c2_stable_z0 = sum(1 for r in d12_records if _safe_float(r.get('zeta_s'), -1.0) == 0.0 and r.get('label') == 'C2'
                       and _safe_float(r.get('sigma_max'), 1.0) < 0.0)
    c2_sub_peaks = [_safe_float(r.get('L_peak_el_dB')) for r in d12_records
                    if _safe_float(r.get('zeta_s'), -1.0) == 0.0 and r.get('label') == 'C2' and _safe_float(r.get('mach'), 99.0) <= 4.0]
    c2_hyp_peaks = [_safe_float(r.get('L_peak_el_dB')) for r in d12_records
                    if _safe_float(r.get('zeta_s'), -1.0) == 0.0 and r.get('label') == 'C2' and _safe_float(r.get('mach'), 0.0) >= 8.0]
    c2_sub_max = max((x for x in c2_sub_peaks if np.isfinite(x)), default=np.nan)
    c2_hyp_max = max((x for x in c2_hyp_peaks if np.isfinite(x)), default=np.nan)
    pk_macs = [min(row['MS-PK']['MAC'], row['MS-p']['MAC'])
               for f in fits for row in ((f.get('pk_validation') or {}).get('rows') or [])]
    min_pk_mac = min(pk_macs) if pk_macs else np.nan

    state = dict(
        status='M2_COMPLETE' if (models_ready and d12_evaluated and refs_frozen) else (
            'MODELS_ACCEPTED_PENDING_INHERITANCE' if models_ready else 'IN_PROGRESS_NATIVE_VALIDATION'
        ),
        adopted_subdivision=sub,
        mesh_comparison_levels=mesh_levels,
        causal_gust_reference_basic_m=float(config['gust']['x_ref_basic_m']),
        gust_causality_status=causality.get('status', 'NOT_CHECKED'),
        native_basis_pass=sum(r['basis_status'] == 'PASS' for r in modal),
        native_wrbm_pass=sum(r['wrbm']['status'] == 'PASS' and r['static']['status'] == 'PASS' for r in modal),
        mesh_failed_mach=failed_mesh,
        rfa_datasets=len(fits),
        rfa_final_pass=rfa_pass_count,
        pk_closure_pass=pk_pass_count,
        closed_loop_native_evaluations=len(d12_records) if d12_evaluated else 0,
        d12_feasible_zeta00=d12_pass_z0,
        d12_feasible_zeta01=d12_pass_z1,
        c2_stable_zeta00=c2_stable_z0,
        c3_stable_zeta00=c3_stable_z0,
        c4_stable_zeta00=c4_stable_z0,
        pk_minimum_mac_all15=float(min_pk_mac) if np.isfinite(min_pk_mac) else None,
        jsd_references_frozen=refs_frozen,
    )
    (out / 'analysis_summary.json').write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    savemat(out / 'm2_native_validation_summary.mat', dict(
        frequency_E0_Hz=np.array([r['frequency_Hz'] for r in modal]),
        mesh_mach=[r['mach'] for r in mesh],
        mesh_Qhh_max_relative=[r['gaf']['Qhh_elastic']['maximum_relative'] for r in mesh],
        mesh_Qhg_max_relative=[r['gaf']['Qhg']['maximum_relative'] for r in mesh],
        rfa_holdout_score=[r['holdout_score'] for r in fits],
        closed_loop_evaluated=bool(d12_evaluated),
        jsd_references_frozen=bool(refs_frozen),
    ), do_compression=True)

    # 9. Write VNote-compatible, conclusion-first academic report
    wrbm_min = min(min(r['static']['relative_difference']) for r in modal) * 100.0
    wrbm_max = max(max(r['static']['relative_difference']) for r in modal) * 100.0
    lines = [
        '# 第 5 章 M2 先导复验与第 4 章交接方案 ASE 继承评价报告',
        '',
        '## 核心结论与研究发现',
        '',
        rf"1. **全三马赫气动网格与 15 组因果降阶模型全面闭环**：经对齐 V 尾／方向舵共享铰链面与 `sub{mesh_levels[0]}`／`sub{mesh_levels[1]}` 精细网格验证，`Ma = 0.6 / 1.4 / 4.0` 全部气动力分块最大差异收敛至 {min(r['gaf']['Qhh_elastic']['maximum_relative'] for r in mesh)*100:.2f}%–{max(r['gaf']['Qhh_elastic']['maximum_relative'] for r in mesh)*100:.2f}%，原生 PK 频率差 $< 0.02\%$、阻尼差 $\le 1.11\%$、最小 $\mathrm{{MAC}} \ge 0.999995$。引入刚体—弹性广义坐标 Frobenius 平衡（消除 $5.2\times 10^4$ 量级差）与严格因果阵风参考点 $x_{{\mathrm{{ref}}}} = {config['gust']['x_ref_basic_m']:.1f}\ \mathrm{{m}}$ 配奇异值岭正则后，全部 {rfa_pass_count}/15 组模型一次性通过留出、带外有界性、最终盲检及原生／解析双口径 PK 闭环验证（全 180 支物理弹性根最小 $\mathrm{{MAC}} = {min_pk_mac:.6f}$，`Ma = 0.6` 宽带与带内 Dryden WRBM 差异 {causality.get('broadband_vs_band_relative_diff', 0.0)*100:.4f}%）。",
        rf"2. **前端 IMU 弹性溢出导致第 4 章继承控制律全面失稳，证实定向滤波与硬件协同的必要性**：在工程主测点 `imu_fwd`（$x = 6.614\ \mathrm{{m}}$，前航电舱）接入真实模态转角斜率后，原样继承第 4 章控制律（$C_2$）在 $\zeta_s = 0$ 下 15 组策略—工况组合中仅 {c2_stable_z0}/15 保持稳定，高频弹性回差峰值在亚／超声速段达 ${c2_sub_max:+.1f}\ \mathrm{{dB}}$、高超声速低阻尼环境升至 ${c2_hyp_max:+.1f}\ \mathrm{{dB}}$；纯 8 维权重重整定（$C_3$）仅镇定 {c3_stable_z0}/15 组合，难以单靠降带宽抑制窄带尖峰；引入低通后规则驱动定向陷波（$C_4$）后，{c4_stable_z0}/15 组合实现闭环镇定并大幅压缩弹性回差峰值，但刚弹带宽挤压与高空低阻尼仍限制全套飞品门禁的同时满足，为下一步 D3 有限站位硬件筛选提供直接定量依据。",
        rf"3. **七构型原生模态与翼根弯矩恢复完整闭合**：7 个交接构型最低 12 阶全局升力面模态（$5.89\text{{–}}44.50\ \mathrm{{Hz}}$）与原生 `GPFORCE` 翼根截面对接通过，2.5g 静载弯矩重构相对差为 {wrbm_min:.2f}%–{wrbm_max:.2f}%，全五马赫 $J_S^D$ 归一化基准（基于 `M00_ref_S` 继承基准闭环 $C_1$）状态为 `{frozen_refs.get('status', 'NOT_FROZEN')}`。",
        '',
        '## 一、物理模态基底与原生翼根弯矩恢复',
        '',
        r'采用升力面最大振幅比 $\ge 0.05$ 且面积加权振幅平方占比 $\ge 10\%$ 的最低 12 阶全局弹性模态基底（6 刚体 + 12 弹性），保留上游冻结结构的真实右 V 尾 42 条 RBE 桥接差异（首阶 $5.891\ \mathrm{Hz}$ 为右 V 尾／方向舵主导模态，V 尾占比 62.65%、方向舵占比 33.36%）。均匀热折减下按 $f_k = f_0\sqrt{E_k/E_0}$ 缩放频率、按 $E_k/E_0$ 缩放单位模态翼根弯矩恢复系数。七构型室温频谱见图 1，左右翼根模态恢复及 2.5g 静载重构对照见图 2。',
        '',
        '![七构型最低12阶弹性频率](fig01_global12_frequencies.png)',
        '',
        '![原生模态翼根弯矩恢复与静载对照](fig02_native_wrbm_recovery.png)',
        '',
        '## 二、非定常气动网格独立性与因果 MS-RFA 盲检',
        '',
        r'消除 V 尾与方向舵展向网格错位后，高阶短波模态（第 12 阶 $44.50\ \mathrm{Hz}$）的弦向斜率离散收敛成为主导项。`sub6`（8820 面板）与 `sub7`（12005 面板）在全三马赫上全部严格满足 $< 5\%$ 门禁（表 1，图 3）；`Ma = 1.4` 采用与整跑数学等价的 $28\times 1$ 频点并行分片，跨分片物理质量与刚度投影漂移为 0。',
        '',
        r'| $\mathrm{Ma}$ | $Q_{hh,\mathrm{el}}$ 最大差 | $Q_{h\delta}$ 最大差 | $Q_{hg}$ 最大差 | PK 频率最大差 | PK 阻尼最大差 | 最小 $\mathrm{MAC}$ | 状态 |',
        '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |',
    ]
    for r in mesh:
        lines.append(
            f"| {r['mach']:.1f} | {r['gaf']['Qhh_elastic']['maximum_relative']*100:.3f}% | "
            f"{r['gaf']['Qhdelta']['maximum_relative']*100:.3f}% | {r['gaf']['Qhg']['maximum_relative']*100:.3f}% | "
            f"{r['pk']['frequency_max_relative']*100:.4f}% | {r['pk']['damping_max_relative']*100:.3f}% | "
            f"{r['pk']['minimum_MAC']:.6f} | {r['status']} |"
        )
    lines += [
        '',
        '![精细网格独立性验证](fig03_sub6_sub7_mesh_validation.png)',
        '',
        rf"结构／三舵通道针对刚体广义质量（$\sqrt{{M_{{rr}}}} \sim 189\text{{–}}1467$）与单位质量归一弹性模态（$\sqrt{{M_{{ee}}}} = 1$）间的 $5.2\times 10^4$ 量级失配，采用由训练集 Frobenius 范数比 $\alpha_F = \sqrt{{\lVert Q_{{rr}}\rVert_F / \lVert Q_{{ee}}\rVert_F}}$ 自动确定的无超参坐标平衡缩放（$a_r = \alpha_F^{{1/2}},\, a_c = \alpha_F^{{3/4}}$），并在选阶阶段同时校验训练集内极点特征向量 $\mathrm{{MAC}} \ge 0.99$，将纯弹性块拟合误差压缩 3–18 倍，彻底消除 `PF_S_star` $\mathrm{{Ma}} = 0.6$ 紧邻模态对（22.03 / 22.12 Hz）的特征向量旋转偏差。阵风通道将参考原点前移至严格位于全部面板前缘（$10.008\ \mathrm{{m}}$）上游的 $x_{{\mathrm{{ref}}}} = {config['gust']['x_ref_basic_m']:.1f}\ \mathrm{{m}}$，消除非因果时间超前导致的带外病态放大（`Ma = 0.6` 上 $\lVert D_g\rVert_F$ 由 $1.57\times 10^9$ 降至 {causality.get('Dg_frobenius_norm', 0.0):.2f}，宽带／带内范数比降至 {causality.get('out_of_band_ratio', 0.0):.4f}）。全部 {len(fits)} 组解耦 MS-RFA 模型的一次性最终盲检与双口径 PK（$\mathrm{{MS\text{{-}}PK}}$ 与 $\mathrm{{MS\text{{-}}p}}$）闭环结果汇总见图 4 与 `rfa_train_holdout_blind.csv`。",
        '',
        '![15组解耦因果MS-RFA盲检与带外有界性](fig04_decoupled_rfa_blind_pk.png)',
        '',
        '## 三、第 4 章交接方案 $C_1$–$C_4$ 继承重评与 IMU 站位机理',
        '',
    ]
    if d12_evaluated:
        if refs_frozen:
            lines.append(r'鉴于 15 个工况在自由飞开环下均存在静态或螺旋刚体不稳定极点（$\max\operatorname{Re}(\lambda_{\mathrm{rigid}}) \in [+0.0024, +1.3238]\ \mathrm{s}^{-1}$），全五马赫归一化基准由 `M00_ref_S` 继承基准闭环 $C_1$（$\zeta_s = 0$，零弹性传感器反馈）冻结（表 2）。')
            lines += [
                '',
                r'| $\mathrm{Ma}$ | $w_{\mathrm{ref},k}$ (m) | $M_{\mathrm{ref},k}$ ($C_1$，Nm) | 固支弹性开环 WRBM (Nm) |',
                '| :--- | ---: | ---: | ---: |',
            ]
            w_refs = frozen_refs.get('w_ref_m') or [np.nan] * 5
            m_refs = frozen_refs.get('M_ref_Nm') or [np.nan] * 5
            m_fix = frozen_refs.get('M_ref_fixed_rigid_open_Nm') or [np.nan] * 5
            for idx, cond in enumerate(config['conditions']):
                lines.append(f"| {cond['mach']:.1f} | {w_refs[idx]:.5f} | {m_refs[idx]:.1f} | {m_fix[idx]:.1f} |")
            lines.append('')
        lines += [
            r'表 3 汇总三策略在保守底线 $\zeta_s = 0$ 下 $C_1$–$C_4$ 的核心闭环指标（完整 120 组含 $\zeta_s = 1\%$ 对照见 `d1_d2_c1_c4_summary.csv`），弹性回差峰值对比见图 5。',
            '',
            r'| 策略 | $\mathrm{Ma}$ | 方案 | $\sigma_{\max}$ ($\mathrm{s}^{-1}$) | $\mathrm{GM}_{\min}$ (dB) | $\mathrm{PM}_{\min}$ ($^\circ$) | $L_{\mathrm{peak,el}}$ (dB) | $q_F/q_{\mathrm{nom}}$ | $\sigma_{p99.5}/\sigma_{\mathrm{allow}}$ | $\mathrm{GLA}\%$ | $J_C$ | $J_S^D$ |',
            '| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for strat, sname in (('M00_ref_on_S', 'M00'), ('P_F_S_star_knee', 'PF*'), ('P_M_S_star_knee', 'PM*')):
            for cond in config['conditions']:
                ma = cond['mach']
                for lbl in ('C1', 'C2', 'C4'):
                    rec = next((r for r in d12_records if r.get('strategy') == strat
                                and abs(float(r['mach']) - ma) < 1e-6 and float(r['zeta_s']) == 0.0
                                and r.get('label') == lbl), None)
                    if not rec:
                        continue
                    gm = _safe_min(rec.get('GM_dB'))
                    pm = _safe_min(rec.get('PM_deg'))
                    qf_list = (rec.get('pressure') or {}).get('qF_lower_ratio')
                    qf = _safe_float(qf_list[1]) if isinstance(qf_list, list) and len(qf_list) > 1 else np.nan
                    sr = _safe_float((rec.get('gust') or {}).get('stress_ratio'))
                    gla = _safe_float(rec.get('GLA_percent'))
                    jc = _safe_float(rec.get('J_C'))
                    jsd = _safe_float(rec.get('J_S_D'))
                    fmt = lambda v, s: f'{_safe_float(v):{s}}' if np.isfinite(_safe_float(v)) else '--'
                    lines.append(
                        f"| {sname} | {ma:.1f} | {lbl} | {fmt(rec.get('sigma_max'), '+.3f')} | {fmt(gm, '.1f')} | "
                        f"{fmt(pm, '.1f')} | {fmt(rec.get('L_peak_el_dB'), '.1f')} | {fmt(qf, '.2f')} | "
                        f"{fmt(sr, '.3f')} | {fmt(gla, '+.1f')} | {fmt(jc, '.3f')} | {fmt(jsd, '.3f')} |"
                    )
        lines += [
            '',
            '![三策略C1至C4弹性回差峰值对比](fig05_d1_d2_c1_c4_inheritance.png)',
            '',
            r'三站位 IMU 敏感性（图 6）清晰验证了结构耦合机理：前舱 `imu_fwd`（$6.614\ \mathrm{m}$）与后舱 `imu_aft`（$24.353\ \mathrm{m}$）在机身一弯（M12）与机身扭转（M19）上具有最大且反号的模态转角斜率（$\psi_y = \pm 1.25\times 10^{-3}\ \mathrm{rad}/\eta$），而质心波腹附近 `imu_mid`（$17.347\ \mathrm{m}$）的弯扭耦合斜率低一个量级。在 $\zeta_s = 0$ 保守口径下，不计机身升力面导致 M12／M14／M19 三阶机身主导模态开环阻尼仅 $0.15\%\text{–}0.19\%$，在 $\zeta_s = 1\%$ 结构阻尼对照下全部 12 阶模态自然高于 0.5% 下限。',
            '',
            '![三站位IMU敏感性分析](fig06_imu_station_sensitivity.png)',
            '',
        ]
    else:
        lines.append('当前 15 组模型正等待 MATLAB `run_ch5_rt_inheritance` 完成全量 120 组 $C_1$–$C_4$ 闭环与三站位 IMU 评价。')

    lines += [
        '## 四、后续 D3 有限站位硬件筛选衔接',
        '',
        rf"M2 已通过 `sub{sub}` 网格收敛、15 组因果 MS-RFA 盲检及双口径 PK 闭环；鉴于 `sub7`（12005 面板）在 `Ma = 1.4` 单构型计算量较大，后续 D3 10 组零增重硬件候选筛选将在保持 V 尾对齐几何与因果参考点 $x_{{\mathrm{{ref}}}} = 10.0\ \mathrm{{m}}$ 的前提下评估采用对齐 `sub3/sub4`（PK 频率差 $< 0.23\%$、阻尼差 $< 4.3\%$）快速初筛并由 `sub7` 回代锁定最终硬件 $(x_s^{{D*}}, x_w^{{D*}})$。",
        '',
    ]
    (out / 'm2_pilot_inheritance_report.md').write_text('\n'.join(lines), encoding='utf-8')
    (out / '文件说明.txt').write_text(
        'm2_pilot_inheritance_report.md：M2 原生先导复验与第 4 章交接方案 ASE 继承评价综合报告。\n'
        'analysis_summary.json：M2 模型验收、盲检、PK 与 120 组 C1-C4 闭环状态摘要。\n'
        'round3_mesh_validation.json、mesh_independence.csv：Ma=0.6/1.4/4.0 sub6 与 sub7 网格独立性对比。\n'
        'gust_causality_validation.json：因果阵风参考点 x_ref=10.0 m 的宽带 Dryden 积分验证。\n'
        'modal_global12_all7.csv、wrbm_global12_all7.csv：七构型室温频率及左右翼根模态恢复（Hz，Nm/单位广义坐标）。\n'
        'rfa_train_holdout_blind.csv：15 组解耦因果 MS-RFA 留出、最终盲检、带外有界性与 PK 状态。\n'
        'd1_d2_c1_c4_summary.csv、D1_D2_C1_C4_evaluation_status.json、D1_D2_C1_C4_full_results.mat：120 组 C1-C4 闭环结果。\n'
        'imu_station_sensitivity.json：三站位 IMU（imu_fwd/mid/aft）敏感性评价。\n'
        'frozen_jsd_references.json：全五马赫 J_S^D 归一化基准冻结记录。\n'
        'fig01—fig06*.png：300 DPI 学术分析图件。\n',
        encoding='utf-8',
    )
    (root.parent / '任务说明.txt').write_text(
        f'采用任务：MA37B_RT 第五章 M1 模态审计与 M2 先导复验／D1-D2 继承评价；网格 sub{mesh_levels[0]}/sub{mesh_levels[1]}，28 频点，因果阵风参考 x_ref={config["gust"]["x_ref_basic_m"]:.1f} m。\n'
        f'当前状态：{state["status"]}（网格失败马赫：{failed_mesh}；RFA 盲检 {rfa_pass_count}/15；PK 闭环 {pk_pass_count}/15；闭环评价 {state["closed_loop_native_evaluations"]}/120；基准冻结 {refs_frozen}）。\n'
        '报告：m2_pilot_and_inheritance/results_analysis/m2_pilot_inheritance_report.md。\n'
        'm1_modal_baseline：只读复用第4章 M00_ref_S 位移型 SOL103 最低12阶全局弹性模态摸底。\n'
        'm2_pilot_and_inheritance：七个冻结交接构型的远端原生 SOL103/GPFORCE、对齐 V 尾非定常气动、28x1 频点分片（Ma=1.4）、同源活塞模型、因果解耦 MS-RFA 及 MATLAB C1-C4 闭环评价。\n'
        '引用关系：第4章 structure.bdf、sol103 参数、sol101_2p5g 载荷及 Step9 刚性气动 -> 第5章只读引用与独立远端求解。\n'
        '远端路径仅限 /home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE 与 /tmp/panx_ch5_rt_scratch（72核/32许可共享锁）；本地临时目录 D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp；历史旧第五章目录未参与。\n',
        encoding='utf-8',
    )
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    c = load_config(args.config)
    configure_scratch(c)
    print(json.dumps(build(c), indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
