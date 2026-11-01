"""Equivalent-time-unit SOL145 diagnostic for the Ma4 ASE near-zero roots.

Only the new diagnostic inputs are written.  In the diagnostic deck one time
unit represents 100 seconds: stiffness and stress units therefore scale by
100**2, and velocities and eigenvalues by 100.  Geometry, mass, Mach and
reduced frequency are unchanged.  Results must be converted back to SI.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from config import ProjectConfig
from Nastran import current_flutter as native
from Nastran.ase_ma4_1g_pole_repair import _same_or_write, require, scratch_check
from Nastran.runner.runner import run_nastran
from Nastran.structure_native import _read_model


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT/'output/MA37_internal_plate_Ma4_1g_ase_rigid_root_diagnostic'
OUTPUT = PROJECT/'output/MA37_ase_state_space_nearzero_resolution'
CASE = OUTPUT/'aircraft_time_scale_100_shfscl_800'
SCRATCH = 'D:/SCRATCH/MA37_ase_nearzero_aircraft'
SCALE = 100.0


def scaled_material(source, scale=SCALE):
    """Replace only the unique MAT1 card, leaving all other bytes untouched."""
    model = _read_model(source)
    require(len(model.materials) == 1 and not model.masses, 'Unexpected material or lumped mass.')
    material = next(iter(model.materials.values()))
    require(material.type == 'MAT1' and material.mid == 1, 'Unexpected structural material.')
    require(math.isclose(material.e, 70e9) and math.isclose(material.g, 26315789473.6842)
            and math.isclose(material.rho, 2700), 'Unexpected material properties.')
    require(all(value in (None, 0, 0.) for value in material.raw_fields()[6:]),
            'Unverified material parameters require additional unit conversion.')
    require(all(element.type in ('CTRIA3', 'CBEAM') for element in model.elements.values()),
            'Unexpected element: dimensional stiffness scaling not established.')
    require(all(prop.type in ('PSHELL', 'PBEAM') for prop in model.properties.values())
            and all(element.type == 'RBE3' for element in model.rigid_elements.values())
            and not any(getattr(model, name) for name in
                        ('dmigs', 'dmis', 'dmijs', 'dmijis', 'dmiks', 'loads', 'dloads')),
            'Unsupported properties, connections, matrices or loads require a separate unit audit.')
    require(not model.params and not model.spcs and not model.mpcs and not model.suport and not model.suport1,
            'The flutter structure contains unexpected constraints or parameters.')
    original = source.read_bytes().splitlines(keepends=True)
    indices = [i for i, line in enumerate(original) if line.startswith((b'MAT1*', b'MAT1    '))]
    require(len(indices) == 1, 'Expected exactly one MAT1 card.')
    start = indices[0]
    end = start+1
    while end < len(original) and original[end][:8].strip().startswith((b'*', b'+')):
        end += 1
    material.e *= scale**2
    material.g *= scale**2
    material.comment = ''
    scaled = material.write_card(size=16, is_double=True).encode('ascii')
    return b''.join(original[:start])+scaled+b''.join(original[end:])


def scaled_flutter(source):
    lines = source.read_text(encoding='ascii').splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.startswith('FLFACT*')
               and line[8:24].strip() == '23005']
    require(len(matches) == 1, 'Expected exactly one velocity FLFACT.')
    idx = matches[0]
    require(math.isclose(float(lines[idx][24:40]), -1207.2228, rel_tol=1e-12),
            'Unexpected original velocity.')
    lines[idx] = lines[idx][:24]+f'{-1207.2228*SCALE:16.8f}'+lines[idx][40:]
    eigrl = [i for i, line in enumerate(lines) if line.startswith('EIGRL*')]
    require(len(eigrl) == 1 and eigrl[0]+1 < len(lines), 'Expected one EIGRL card.')
    continuation = eigrl[0]+1
    require(lines[continuation].startswith('*') and
            math.isclose(float(lines[continuation][40:56]), 8.), 'Unexpected EIGRL SHFSCL.')
    lines[continuation] = (lines[continuation][:40]+f'{8*SCALE:16.8f}'
                           +lines[continuation][56:])
    return ''.join(lines).encode('ascii')


def prepare(*, read_only=False):
    require(SOURCE.is_dir() and not CASE.is_symlink(), 'Invalid diagnostic source or destination.')
    source_case = SOURCE/'native_pk_check'
    native.completed(source_case, 'main_sol145', zona=True)
    structure = scaled_material(SOURCE/'structure.bdf')
    flutter = scaled_flutter(source_case/'flutter_parameters.bdf')
    def keep_or_verify(path, contents):
        if read_only:
            require(path.is_file() and path.read_bytes() == contents,
                    'Postprocessing input is missing or differs: '+str(path))
        else:
            _same_or_write(path, contents)
    keep_or_verify(OUTPUT/'time_scaled_structure.bdf', structure)
    keep_or_verify(OUTPUT/'time_scaled_aero_flutter.bdf', (SOURCE/'aero_flutter.bdf').read_bytes())
    keep_or_verify(CASE/'flutter_parameters.bdf', flutter)
    deck = (source_case/'main_sol145.bdf').read_text(encoding='ascii')
    require(deck.count("INCLUDE '../structure.bdf'") == 1 and
            deck.count("INCLUDE '../aero_flutter.bdf'") == 1, 'Unexpected source INCLUDEs.')
    deck = deck.replace("INCLUDE '../structure.bdf'", "INCLUDE '../time_scaled_structure.bdf'")
    deck = deck.replace("INCLUDE '../aero_flutter.bdf'", "INCLUDE '../time_scaled_aero_flutter.bdf'")
    keep_or_verify(CASE/'main_sol145.bdf', deck.encode('ascii'))
    model = _read_model(OUTPUT/'time_scaled_structure.bdf')
    mat = model.materials[1]
    require(math.isclose(mat.e, 70e9*SCALE**2, rel_tol=1e-11)
            and math.isclose(mat.g, 26315789473.6842*SCALE**2, rel_tol=1e-10)
            and math.isclose(mat.rho, 2700), 'Scaled material readback failed.')
    flight = _read_model(CASE/'flutter_parameters.bdf')
    require(math.isclose(float(flight.flfacts[23005].factors[0]), -1207.2228*SCALE)
            and len(flight.methods) == 1 and flight.methods[1].nd == 50
            and math.isclose(flight.methods[1].shfscl, 8*SCALE),
            'Scaled velocity, mode-count or SHFSCL readback failed.')
    old = _read_model(source_case/'flutter_parameters.bdf')
    require(sorted(float(k) for m in old.mkaeros for k in m.reduced_freqs) ==
            sorted(float(k) for m in flight.mkaeros for k in m.reduced_freqs),
            'Reduced frequency table changed.')
    return CASE


def run():
    directory = prepare()
    marker = directory/'solver_attempt.json'
    if marker.exists():
        prior = json.loads(marker.read_text(encoding='utf-8'))
        require(prior['status'] == 'COMPLETE', 'Previous attempt failed or is still running; preserve it.')
        native.completed(directory, 'main_sol145', zona=True)
        return
    require(not any((directory/('main_sol145'+ext)).exists() for ext in ('.f04','.f06','.log','.op2')),
            'Unregistered native output already exists.')
    scratch_check(SCRATCH)
    config = ProjectConfig.from_json(PROJECT/'project_config_ase_ma4_1g_rigid_root_diagnostic.json')
    config.nastran_command_args = ['memory=16gb', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
        'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'sdir='+SCRATCH]
    marker.write_text(json.dumps({'status': 'STARTED', 'time_unit_seconds': SCALE}), encoding='utf-8')
    try:
        result = run_nastran(directory, config, bdf_filename='main_sol145.bdf')
        native.completed(directory, 'main_sol145', result, zona=True)
        require((directory/'native_basis.op4').is_file() and (directory/'native_pk_vectors.op4').is_file(),
                'Native basis or PK vectors were not exported.')
        marker.write_text(json.dumps({'status': 'COMPLETE', 'time_unit_seconds': SCALE}), encoding='utf-8')
    except Exception as exc:
        marker.write_text(json.dumps({'status': 'FAIL', 'error': str(exc)}, ensure_ascii=False), encoding='utf-8')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--postprocess-only', action='store_true')
    args = parser.parse_args()
    if args.run:
        run()
        from Nastran.ase_time_scaled_analysis import check_and_analyze
        print(json.dumps(check_and_analyze(), ensure_ascii=False, indent=2))
    elif args.postprocess_only:
        from Nastran.ase_time_scaled_analysis import check_and_analyze
        print(json.dumps(check_and_analyze(), ensure_ascii=False, indent=2))
    else:
        print(prepare())
