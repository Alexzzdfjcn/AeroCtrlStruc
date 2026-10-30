"""Export Ma4 structural GAF samples in the time-scaled native modal basis."""

from __future__ import annotations

import argparse
import filecmp
import json
import re
from pathlib import Path

import numpy as np

from config import ProjectConfig
from Nastran import ase_time_scaled_validation as scaled
from Nastran import current_flutter as native
from Nastran.ase_actuator import read_matrices
from Nastran.ase_ma4_1g_pole_repair import _same_or_write, require, scratch_check
from Nastran.flutter_speed import read_native_basis
from Nastran.runner.runner import run_nastran


CASE = scaled.OUTPUT/'aircraft_low_frequency_gaf_export_only'
SCRATCH = 'D:/SCRATCH/MA37_ase_nearzero_gaf_export'
K = (1e-7, 1e-6, 1e-5, 1e-4, .001, .01, .1, 1., 3.)


def prepare(*, read_only=False):
    source = scaled.prepare(read_only=True)
    marker = json.loads((source/'solver_attempt.json').read_text(encoding='utf8'))
    require(marker.get('status') == 'COMPLETE', 'The 44-frequency native reference is not complete.')
    native.completed(source, 'main_sol145', zona=True)
    lines = (source/'flutter_parameters.bdf').read_text(encoding='ascii').splitlines(keepends=True)
    first = [i for i, line in enumerate(lines) if line.startswith('MKAERO1')]
    require(first and all(line.startswith(('MKAERO1', '        ')) or not line.strip()
                          for line in lines[first[0]:]), 'Unexpected source MKAERO layout.')
    model = scaled._read_model(source/'flutter_parameters.bdf')
    model.mkaeros.clear()
    card = model.add_mkaero1([4.], list(K))
    flutter = (''.join(lines[:first[0]])+card.write_card(size=8)).encode('ascii')
    deck = (source/'main_sol145.bdf').read_text(encoding='ascii')
    at = "ALTER 'sys108 = getsys'"
    require(deck.count(at) == 1, 'The FLUTTER export insertion point is not unique.')
    assigns = ''.join(f"ASSIGN OUTPUT4='gaf_{i:03d}.op4',UNIT={100+i},FORM=FORMATTED\n"
                      for i in range(1, len(K)+1))
    dmap = ("ALTER 'SDR1.*QHH'\nTYPE PARM,,I,N,QEXUNIT $\nQEXUNIT=100+CNTR $\n"
        "OUTPUT4 QHH,,,,//0/QEXUNIT/0//17 $\n"
        "MESSAGE //'LOW GAF'/CNTR/MACHNO/KBAR/IKBAR $\n"
        "SDR1 ,,QHH,,,,,,,,,,,/,QHHA,/CNTR/'STATICS' $\n")
    deck = assigns+deck.replace(at, dmap+at, 1)
    basis = 'OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $\n'
    require(deck.count(basis) == 1, 'Native basis export location is not unique.')
    deck = deck.replace(basis, basis+"MESSAGE //'LOW GAF EXPORT COMPLETE - NO ROOT SCAN' $\nEXIT $\n", 1)
    for path, contents in ((CASE/'main_sol145.bdf', deck.encode('ascii')),
                           (CASE/'flutter_parameters.bdf', flutter)):
        if read_only:
            require(path.is_file() and path.read_bytes() == contents, 'Export input is missing or changed: '+str(path))
        else:
            _same_or_write(path, contents)
    result = scaled._read_model(CASE/'flutter_parameters.bdf')
    actual = sorted({float(k) for m in result.mkaeros for k in m.reduced_freqs})
    require(np.allclose(actual, K, rtol=1e-10, atol=1e-12) and len(actual) == len(K),
            'Native GAF frequency readback differs.')
    return CASE


def run():
    directory = prepare()
    marker = directory/'solver_attempt.json'
    if marker.exists():
        prior = json.loads(marker.read_text(encoding='utf8'))
        require(prior['status'] == 'COMPLETE', 'Existing export failed or was interrupted; preserve it.')
        native.completed(directory, 'main_sol145', zona=True)
        return
    require(not any((directory/('main_sol145'+ext)).exists() for ext in ('.f04','.f06','.log','.op2'))
            and not any(directory.glob('gaf_*.op4')), 'Unregistered native output already exists.')
    scratch_check(SCRATCH)
    config = ProjectConfig.from_json(scaled.PROJECT/'project_config_ase_ma4_1g_rigid_root_diagnostic.json')
    config.nastran_command_args = ['memory=16gb', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
        'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'sdir='+SCRATCH]
    marker.write_text(json.dumps({'status':'STARTED','k_count':len(K)}), encoding='utf8')
    try:
        result = run_nastran(directory, config, bdf_filename='main_sol145.bdf')
        native.completed(directory, 'main_sol145', result, zona=True)
        require('^^^LOW GAF EXPORT COMPLETE - NO ROOT SCAN' in
                (directory/'main_sol145.f06').read_text(errors='replace'),
                'Explicit native matrix-export completion marker is missing.')
        require(all((directory/f'gaf_{i:03d}.op4').is_file() for i in range(1, len(K)+1)),
                'A native GAF matrix is missing.')
        marker.write_text(json.dumps({'status':'COMPLETE','k_count':len(K)}), encoding='utf8')
    except Exception as exc:
        marker.write_text(json.dumps({'status':'FAIL','error':str(exc)}, ensure_ascii=False), encoding='utf8')
        raise


def read_export():
    directory = prepare(read_only=True)
    marker = json.loads((directory/'solver_attempt.json').read_text(encoding='utf8'))
    require(marker['status'] == 'COMPLETE', 'Native GAF export is not complete.')
    native.completed(directory, 'main_sol145', zona=True)
    require('^^^LOW GAF EXPORT COMPLETE - NO ROOT SCAN' in
            (directory/'main_sol145.f06').read_text(errors='replace'),
            'Explicit native matrix-export completion marker is missing.')
    inputs = [directory/'main_sol145.bdf', directory/'flutter_parameters.bdf',
              scaled.OUTPUT/'time_scaled_structure.bdf', scaled.OUTPUT/'time_scaled_aero_flutter.bdf']
    require(native.fresh_native(directory, inputs), 'Native GAF export is stale.')
    trace = re.findall(r'\^\^\^LOW GAF\s*(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)',
                       (directory/'main_sol145.f06').read_text(errors='replace'))
    require(len(trace) == len(K), 'Native Mach/frequency export trace is incomplete.')
    for i, (number, mach, k) in enumerate(trace, 1):
        require(int(number) == i and np.isclose(float(mach), 4., rtol=1e-10)
                and np.isclose(float(k), K[i-1], rtol=1e-8, atol=1e-14),
                'Native Mach/frequency export trace is inconsistent.')
    # Require the complete OP4 (including all PHDH rows) to be byte-identical.
    # An estimated transform differs from I at ~1e-13 and introduces spurious
    # rigid/elastic KHH terms large enough to contaminate near-zero force balance.
    basis = directory/'native_basis.op4'
    reference = scaled.CASE/'native_basis.op4'
    require(basis.is_file() and reference.is_file() and filecmp.cmp(basis, reference, shallow=False),
            'The complete native modal-basis OP4 is not byte-identical to the root calculation.')
    phi, mass, stiffness = read_native_basis(basis, 50)
    require(np.isfinite(phi).all() and np.isfinite(mass).all() and np.isfinite(stiffness).all(),
            'The native MHH/KHH/PHDH basis is nonfinite.')
    transform, residual = np.eye(50), 0.
    matrices = []
    for i in range(1, len(K)+1):
        matrix = read_matrices(directory/f'gaf_{i:03d}.op4').get('QHH')
        require((directory/f'gaf_{i:03d}.op4').stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs),
                'Native QHH is older than its input.')
        require(matrix is not None and matrix.shape == (50, 50) and np.isfinite(matrix).all(),
                'Incomplete or nonfinite native QHH at index '+str(i))
        matrices.append(matrix)
    return np.asarray(K), np.asarray(matrices), transform, residual


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--postprocess-only', action='store_true')
    args = parser.parse_args()
    if args.run:
        run()
        print('Native GAF export completed.')
    elif args.postprocess_only:
        k, q, _, residual = read_export()
        print(json.dumps({'status': 'PASS', 'k_count':len(k), 'shape':list(q.shape),
                          'basis_residual':residual}))
    else:
        print(prepare())
