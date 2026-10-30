"""One physical-state MSC reference with the frozen 36-point TCUB table."""

from Nastran.output_layout import locate_result

from Nastran.output_layout import copy_result, read_result_text, result_is_file, unlink_result, write_result_text

import shutil
from types import SimpleNamespace

import numpy as np

from Nastran.ase_actuator import csv_rows
from Nastran.ase_elastic import native_elastic_roots
from Nastran.ase_validation import file_hash, solver_messages
from Nastran.ase_state_space import require
from Nastran.flutter_density import write_pressure_deck
from Nastran.flutter_diagnostics import write_csv
from Nastran.runner import run_nastran


INCLUDES = ('structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf', 'caero_flutter_model.bdf')


def prepare_reference(config, native, source, target):
    require(not target.is_symlink() and all(not target.resolve().is_relative_to(p.resolve())
            and not p.resolve().is_relative_to(target.resolve()) for p in (native, source)),
            'Reference output overlaps frozen source evidence.')
    target.mkdir(parents=True, exist_ok=True)
    managed = ['elastic_native.op4', 'reference_status.csv', 'elastic_reference_roots.csv',
               'reference_evidence.csv', 'solver_message_audit.csv']
    managed += [f'gaf_{i:02d}.op4' for i in range(1, 37)]
    for name in managed:
        path = target/name
        require(not path.is_symlink() and path.resolve().parent == target.resolve(), 'Unsafe reference output.')
        unlink_result(path, missing_ok=True)
    for name in INCLUDES:
        require(file_hash(native/'coupled'/name) == file_hash(source/name),
                f'The accepted structure/aero include differs: {name}')
        copy_result(source/name, target/name)
    with np.load(locate_result(native/'native_generalized_matrices.npz')) as data:
        ks = data['k'].copy()
    require(len(ks) == 36 and np.all(np.diff(ks) > 0), 'Exactly the frozen 36 k values are required.')
    settings = SimpleNamespace(density=.52517, sound_speed_m_s=308.0655, pk_interpolation='TCUB')
    deck, points = write_pressure_deck(config, settings, target, .6, 50, [config.q_inf], ks, 1e-6,
                                       exclude_rigid=True)
    text = read_result_text(deck, encoding='ascii')
    require('NSM = 19001' in text and 'TFL' not in text, 'Mass selection or no-control reference changed.')
    assignments = ["ASSIGN OUTPUT4='elastic_native.op4',UNIT=90,FORM=FORMATTED"]
    assignments += [f"ASSIGN OUTPUT4='gaf_{i:02d}.op4',UNIT={100+i},FORM=FORMATTED"
                    for i in range(1, 37)]
    dmap = ["COMPILE FLUTTER SOUIN=MSCSOU NOLIST", "ALTER 'IKBAR=NINT'",
        'IKBAR=NINT(1.E8*KBAR) $', "ALTER 'SDR1.*QHH'", 'TYPE PARM,,I,N,ASEUNIT $',
        'ASEUNIT=100+CNTR $', 'OUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $',
        "MESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $", "ALTER 'sys108 = getsys'",
        'OUTPUT4 MHH,BHH,KHH,PHDH,//0/90/0//17 $', 'ENDALTER',
        'COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
        'IKBAR=NINT(1.E8*KBAR) $', 'ENDALTER', 'DIAG 50']
    text = text.replace('SOL 145', '\n'.join(assignments)+'\nSOL 145\n'+'\n'.join(dmap), 1)
    write_result_text(deck, text, encoding='ascii')
    plan = csv_rows(native/'mkaero_refinement_plan.csv')
    require(np.array_equal(ks, [float(r['k_written']) for r in plan]), 'Frozen roles and actual k differ.')
    write_csv(target/'reference_inputs.csv', [dict(file=name, sha256=file_hash(target/name)) for name in INCLUDES])
    return points, plan


def solve_reference(config, target):
    print('MSC SOL145: 36-point TCUB, original modes 7--50, one pressure point', flush=True)
    run = run_nastran(target, config, bdf_filename='main_sol145.bdf')
    return audit_reference(config, target, run.returncode, run.elapsed_seconds)


def audit_reference(config, target, returncode, elapsed_seconds):
    messages = []
    for suffix in ('.f06', '.f04', '.log'):
        messages += solver_messages(target/('main_sol145'+suffix))
    write_csv(target/'solver_message_audit.csv', messages)
    require(not any(r['status'] in ('FAIL', 'UNVERIFIED') for r in messages), 'MSC calculation message audit failed.')
    require(returncode == 0 and result_is_file(target/'main_sol145.op2'), 'Native reference did not complete.')
    _, roots = native_elastic_roots(target, config.q_inf, .6*308.0655)
    from cpylog import SimpleLogger
    from pyNastran.op2.op2 import read_op2
    op2 = read_op2(str(target/'main_sol145.op2'), log=SimpleLogger(level='error'), debug=False)
    require(bool(op2.eigenvectors), 'Reference OP2 normal modal basis is unreadable.')
    for root in roots:
        uncertainty = max(1e-8, 1e-6*abs(complex(root['eigenvalue_real'], root['eigenvalue_imag'])))
        root['growth_status'] = ('UNRESOLVED_NEAR_ZERO' if abs(root['eigenvalue_real']) <= uncertainty
                                 else 'RESOLVED_ORIGINAL_SIGN')
    write_csv(target/'elastic_reference_roots.csv', [{k:v for k,v in r.items() if k != 'coordinates'} for r in roots])
    write_csv(target/'reference_status.csv', [dict(status='PASS', root_count=len(roots), k_count=36,
        elapsed_seconds=elapsed_seconds, physical_q_pa=config.q_inf, mach=.6, interpolation='TCUB',
        near_zero_root_count=sum(r['growth_status'] == 'UNRESOLVED_NEAR_ZERO' for r in roots))])
    evidence = [p for p in target.iterdir() if result_is_file(p) and p.suffix in ('.bdf', '.f06', '.f04', '.log', '.op2', '.op4')]
    write_csv(target/'reference_evidence.csv', [dict(file=str(p.resolve()), sha256=file_hash(p)) for p in evidence])
    return roots
