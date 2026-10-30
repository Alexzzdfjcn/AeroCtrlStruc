"""Small MSC PK numerical reproduction; independent of the aircraft model."""

from __future__ import annotations

import argparse
from pathlib import Path

from pyNastran.bdf.bdf import read_bdf

from config import ProjectConfig
from Nastran.ase_ma4_1g_pole_repair import scratch_check
from Nastran.runner.runner import run_nastran


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'output/MA37_ase_state_space_nearzero_resolution'
CASES = {'wide': ('two_mode_probe_cache_fixed', 3e5, 1.8e-7, 1.),
         'narrow': ('two_mode_probe_narrow_span', 3e3, 1.8e-7, 1.),
         'raised': ('two_mode_probe_raised_low_mode', 3e5, 1.8e-5, 1.),
         'raised100': ('two_mode_probe_higher_low_mode', 3e5, 1.8e-3, 1.),
         'basis': ('two_mode_probe_native_basis', 3e5, 1.8e-7, 1.),
         'export': ('two_mode_probe_full_export', 3e5, 1.8e-7, 1.),
         'export_clean': ('two_mode_probe_full_export_clean', 3e5, 1.8e-7, 1.),
         'time_scale': ('two_mode_probe_time_scale', 3e9, 1.8e-3, 100.)}
SOURCE = Path('D:/Program Files/MSC.Software/MSC_Nastran/2024.1/msc20241/nast/demo/v14501q.dat')
SCRATCH = 'D:/SCRATCH/MA37_ase_nearzero_probe'


def prepare(case='wide'):
    if not SOURCE.is_file():
        raise FileNotFoundError(f'MSC reference case missing: {SOURCE}')
    name, high_stiffness, low_stiffness, time_scale = CASES[case]
    probe = OUTPUT/name
    probe.mkdir(parents=True, exist_ok=True)
    bulk = probe/'probe_bulk.bdf'
    deck = probe/'main_sol145.bdf'
    if bulk.exists() or deck.exists():
        raise FileExistsError('Probe input already exists; preserve it rather than overwrite.')
    model = read_bdf(str(SOURCE), xref=False, debug=False)
    model.executive_control_lines = []
    model.case_control_deck = None
    model.punch = True
    model.elements[103].k = low_stiffness
    model.elements[105].k = high_stiffness
    model.methods.clear()
    model.cMethods.clear()
    model.flfacts.clear()
    model.flutters.clear()
    model.mkaeros.clear()
    model.add_eigrl(1, nd=2, norm='MASS')
    model.add_flfact(1, [1e-15])
    model.add_flfact(2, [0.])
    model.add_flfact(3, [-100.*time_scale])
    model.aero.velocity = 100.*time_scale
    model.add_flutter(3, 'PK', 1, 2, 3, imethod='L', nvalue=2, epsilon=1e-7)
    model.add_mkaero1([0.], [1e-7, 1e-6, 1e-5, .001, .01, .1, 1., 3.])
    model.add_param('POST', [-1])
    model.write_bdf(str(bulk), size=16, is_double=True, enddata=False)
    lines = bulk.read_text(encoding='ascii').splitlines(keepends=True)
    flutter = [i for i, line in enumerate(lines) if line.startswith('FLUTTER ')]
    if len(flutter) != 1 or lines[flutter[0]][48:56].strip() != 'L':
        raise ValueError('Unexpected probe FLUTTER card layout.')
    i = flutter[0]
    lines[i] = lines[i][:48]+'    TCUB'+lines[i][56:]
    bulk.write_text(''.join(lines), encoding='ascii')
    gaf_assignments = ''.join(f"ASSIGN OUTPUT4='gaf_{i:03d}.op4',UNIT={100+i},FORM=FORMATTED\n"
                              for i in range(1, 9)) if case in ('export', 'export_clean') else ''
    gaf_alter = ("ALTER 'SDR1.*QHH'\nTYPE PARM,,I,N,PBUUNIT $\nPBUUNIT=100+CNTR $\n"
        "OUTPUT4 QHH,,,,//0/PBUUNIT/0//17 $\n"
        "MESSAGE //'PROBE GAF'/CNTR/MACHNO/KBAR/IKBAR $\n"
        "SDR1 ,,QHH,,,,,,,,,,,/,QHHA,/CNTR/'STATICS' $\n") if case in ('export', 'export_clean') else ''
    deck.write_text("ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=FORMATTED\n" + gaf_assignments +
        "SOL 145\nCOMPILE FLUTTER SOUIN=MSCSOU NOLIST\nALTER 'IKBAR=NINT'\n"
        "IKBAR=NINT(1.0E+08*KBAR) $\n" + gaf_alter + "ALTER 'sys108 = getsys'\n"
        "OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $\nENDALTER\nCOMPILE PFAERO SOUIN=MSCSOU NOLIST\n"
        "ALTER 'IKBAR=NINT'\nIKBAR=NINT(1.0E+08*KBAR) $\nENDALTER\nDIAG 39\nCEND\n"
        'TITLE = Two mode low frequency numerical probe\n'
        'METHOD = 1\nFMETHOD = 3\nSVECTOR(PLOT) = ALL\nDISPLACEMENT(PLOT) = ALL\n'
        "BEGIN BULK\nINCLUDE 'probe_bulk.bdf'\nENDDATA\n", encoding='ascii')
    return deck


def run(case='wide'):
    probe = OUTPUT/CASES[case][0]
    deck = probe/'main_sol145.bdf'
    if not deck.is_file():
        raise FileNotFoundError('Prepare the two-mode probe first.')
    marker = probe/'solver_attempt.txt'
    if marker.exists():
        raise RuntimeError('A probe solver attempt already exists; preserve it.')
    if any((probe/('main_sol145'+suffix)).exists() for suffix in ('.f06', '.f04', '.log', '.op2')):
        raise RuntimeError('Unregistered native files exist; preserve them.')
    config = ProjectConfig.from_json(ROOT/'project_config_ase_ma4_1g_rigid_root_diagnostic.json')
    config.nastran_command_args = ['memory=16gb', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
        'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'sdir='+SCRATCH]
    scratch_check(SCRATCH)
    marker.write_text('STARTED\n', encoding='ascii')
    try:
        result = run_nastran(probe, config, bdf_filename='main_sol145.bdf')
        if result.returncode or result.timed_out or result.has_fatal:
            raise RuntimeError('MSC probe did not complete normally.')
        marker.write_text('COMPLETE\n', encoding='ascii')
    except Exception as exc:
        marker.write_text('FAIL: '+str(exc)+'\n', encoding='utf-8')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--case', choices=sorted(CASES), default='wide')
    args = parser.parse_args()
    if args.run:
        run(args.case)
    else:
        print(prepare(args.case))
