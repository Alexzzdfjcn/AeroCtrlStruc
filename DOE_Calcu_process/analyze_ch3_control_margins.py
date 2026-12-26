"""Export Chapter 3 control-margin release tables (CoOpt and native replay)."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_COOPT = PROJECT / 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis'
DEFAULT_BACKSUB = PROJECT / 'output/MA37B_RT_Morph_Knee_backsubstitution/results_analysis'

DE_LIMIT_DEG = 40.0
DA_LIMIT_DEG = 20.0
DR_LIMIT_DEG = 30.0
RATE_LIMIT_DEG_S = 60.0
TRIM_DE_LIMIT_DEG = 20.0


def build_margin_table(details, tzero=None, merge_keys=('strategy', 'Mach')):
    """Compute trim/dynamic deflection & rate margins, stability indices, and tzero metrics."""
    df = details.copy()
    if tzero is not None and len(tzero):
        tz_cols = [c for c in tzero.columns if c.startswith('tzero_')]
        df = df.merge(tzero[list(merge_keys) + tz_cols], on=list(merge_keys), how='left')
    df['trim_de_margin_deg'] = TRIM_DE_LIMIT_DEG - np.abs(df['trim_elevator_deg'].astype(float))
    df['dyn_de_margin_deg'] = DE_LIMIT_DEG - df['elevator_peak_deg'].astype(float)
    df['dyn_da_margin_deg'] = DA_LIMIT_DEG - df['aileron_peak_deg'].astype(float)
    df['dyn_dr_margin_deg'] = DR_LIMIT_DEG - df['rudder_peak_deg'].astype(float)
    df['dyn_de_rate_margin_deg_s'] = RATE_LIMIT_DEG_S - df['elevator_rate_peak_deg_s'].astype(float)
    df['dyn_da_rate_margin_deg_s'] = RATE_LIMIT_DEG_S - df['aileron_rate_peak_deg_s'].astype(float)
    df['dyn_dr_rate_margin_deg_s'] = RATE_LIMIT_DEG_S - df['rudder_rate_peak_deg_s'].astype(float)
    df['GM_min_dB'] = df[['GM_e_dB', 'GM_a_dB', 'GM_r_dB']].astype(float).min(axis=1)
    df['PM_min_deg'] = df[['PM_e_deg', 'PM_a_deg', 'PM_r_deg']].astype(float).min(axis=1)
    cols = [
        *merge_keys, 'LD_ratio', 'J_Ck', 'all_feasible', 'no_saturation',
        'trim_elevator_deg', 'trim_de_margin_deg',
        'elevator_peak_deg', 'dyn_de_margin_deg',
        'aileron_peak_deg', 'dyn_da_margin_deg',
        'rudder_peak_deg', 'dyn_dr_margin_deg',
        'elevator_rate_peak_deg_s', 'dyn_de_rate_margin_deg_s',
        'aileron_rate_peak_deg_s', 'dyn_da_rate_margin_deg_s',
        'rudder_rate_peak_deg_s', 'dyn_dr_rate_margin_deg_s',
        'detLN', 'Cn_beta_dyn', 'LCDP',
        'GM_e_dB', 'GM_a_dB', 'GM_r_dB', 'GM_min_dB',
        'PM_e_deg', 'PM_a_deg', 'PM_r_deg', 'PM_min_deg',
    ]
    for c in df.columns:
        if c.startswith('tzero_') and c not in cols:
            cols.append(c)
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values(list(merge_keys)).reset_index(drop=True)


def run_export(coopt_dir=DEFAULT_COOPT, backsub_dir=DEFAULT_BACKSUB):
    outputs = {}
    coopt_dir = Path(coopt_dir)
    backsub_dir = Path(backsub_dir)
    coopt_det = coopt_dir / 'strategy_per_mach_details.csv'
    if coopt_det.exists():
        details = pd.read_csv(coopt_det, encoding='utf-8-sig')
        tz_path = coopt_dir / 'ch3_openloop_tzero.csv'
        tzero = pd.read_csv(tz_path, encoding='utf-8-sig') if tz_path.exists() else None
        out = coopt_dir / 'ch3_control_margin_release.csv'
        table = build_margin_table(details, tzero=tzero, merge_keys=('strategy', 'Mach'))
        table.to_csv(out, index=False, encoding='utf-8-sig')
        outputs['coopt'] = str(out)
    bs_det = backsub_dir / 'native_replay_comparison.csv'
    if bs_det.exists():
        details = pd.read_csv(bs_det, encoding='utf-8-sig')
        tz_path = backsub_dir / 'ch3_openloop_tzero.csv'
        tzero = pd.read_csv(tz_path, encoding='utf-8-sig') if tz_path.exists() else None
        out = backsub_dir / 'ch3_native_control_margin_release.csv'
        table = build_margin_table(details, tzero=tzero, merge_keys=('strategy', 'model', 'Mach'))
        table.to_csv(out, index=False, encoding='utf-8-sig')
        outputs['backsub'] = str(out)
    return outputs


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coopt-dir', type=Path, default=DEFAULT_COOPT)
    p.add_argument('--backsub-dir', type=Path, default=DEFAULT_BACKSUB)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    print(run_export(args.coopt_dir, args.backsub_dir))


if __name__ == '__main__':
    main()
