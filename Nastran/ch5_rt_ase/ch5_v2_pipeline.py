"""Isolated Chapter 5 v2 ASE / physical gust pipeline.

Usage: python -B -m Nastran.ch5_rt_ase.ch5_v2_pipeline COMMAND [--config FILE]
check is read-only. prepare/postprocess/report are local; repeat prepare after
modal recovery to create GAF inputs, then postprocess to fit RFA / prepare PK.
Stage A sub4 uses single decks; sub6/sub7 use 28 frequency shards. D1/D2
M00 sub6 is a mesh/PK check only; its sub6/sub7 gate precedes MATLAB export.
run requires BOTH --run and solver_enabled=true in the selected v2 config.
run --collect fetches an existing batch rather than submitting it. No command
invokes Fluent. MATLAB evaluation is a separate local/Linux batch operation:
run_ch5_rt_v2_eval(configPath, manifestPath, outputJson).

All paths in the JSON are relative to the repository, except absolute paths.
Remote credentials use MA37B_SSH_PASSWORD through the existing cluster client.
The two nodes use profile ch5_v2, detached nohup workers, smp=1 and <=32 jobs
per node. Thermal perturbations and the step appendix reuse nominal packets.
Outputs replace corresponding fixed case files; no history directories are
cleaned. Exit 0: requested operation completed (inspect status for pending
native results); exit 2: invalid input, missing prerequisite or failed gate.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat, savemat, whosmat

from Nastran.ch5_rt_ase.config import (
    ROOT, V2_CONFIG, V2_OUTPUT, hardware_mass, load_config, output_path,
    output_scope, require,
)

MACHS = (.6, 1.4, 4., 8., 12.)
SHAPES = ('M00_ref_S', 'PF_S_star') + tuple(
    'PM_S_star_Ma' + str(m).replace('.', 'p') for m in MACHS)
STATIONS = (6.6136, 7.5395, 8.4574, 9.3681)
STRUCTURES = {
    'S0_v2': [.7892707702237618, .5138487927483933, .6306157226573814, .7882172598238828],
    'S1_root_stiff': [.95, .5138487927483933, .6306157226573814, 1.],
    'S2_vtail_stiff': [.7892707702237618, .5138487927483933, 1., .7882172598238828],
    'S3_min_mass': [.6, .5, .55, .65],
    'S4_tip_heavy': [.7, .8, .6306157226573814, .7882172598238828],
    'S_base_xs0': [1., 1., 1., 1.],
}
GRID = ([("S0_v2", x) for x in STATIONS]
        + [("S1_root_stiff", x) for x in (STATIONS[0], STATIONS[2])]
        + [("S2_vtail_stiff", STATIONS[0])]
        + [("S3_min_mass", x) for x in (STATIONS[0], STATIONS[2])]
        + [("S4_tip_heavy", STATIONS[0])]
        + [("S_base_xs0", x) for x in (STATIONS[0], STATIONS[2])])


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = output_path(path, {'schema': 'ch5_rt_ase_v2'})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (path.parent / '文件说明.txt').write_text(
        '本目录保存 Chapter 5 v2 当前阶段数据。\n'
        'analysis_summary.json：阶段状态与必要依赖；manifest.json：硬件、外形、网格与原生任务。\n'
        'modal_basis.mat：E0=70 GPa 物理模态及 WRBM；native_modal_stress.mat：原生壳应力恢复。\n'
        'evaluator_input.json：MATLAB 评估输入；eval.json：各热层、阻尼、控制器与指令结果。\n', encoding='utf-8')


def validate_config(config):
    require(config['schema'] == 'ch5_rt_ase_v2', 'Only the isolated v2 schema is accepted.')
    for key, leaf in [('output_dir', 'm1_modal_baseline'), ('m2_output_dir', 'm2_pilot_and_inheritance'),
                      ('m3_output_dir', 'm3_hardware_screening'), ('m4_output_dir', 'm4_morph_coopt')]:
        require(Path(config[key]).resolve() == V2_OUTPUT / leaf, f'Locked output changed: {key}')
    require(config['hardware']['structures'] == STRUCTURES, 'Locked six-structure grid changed.')
    require(config['hardware']['stations_m'] == list(STATIONS), 'Only exact mirror-closed real frames are allowed.')
    expected = [dict(id=f'D3_{i:02d}', structure=s, x_w_m=x) for i, (s, x) in enumerate(GRID, 1)]
    require(config['hardware']['candidates'] == expected, 'Locked 12-candidate grid changed.')
    require(config['hardware']['mass_struct_max_kg'] == 31665.307232326591, 'Mass cap changed.')
    require(config['hardware']['nonstructural_mass_kg'] == 4000, 'Mounted mass changed.')
    require(config['symmetry'] == dict(strict_y0=True, selected_counts=dict(S=6, A=6, MIXED=0),
                                       frame_mirror_closed=True), 'Strict symmetry contract changed.')
    nominal = [70., 70., 59.5, 59.5, 59.5]
    boundary = [70., 70., 56., 35., 35.]
    allow = [233.333333, 233.333333, 198.333333, 198.333333, 198.333333]
    for key, expected_values in [('E_GPa', nominal), ('E_nominal_GPa', nominal),
                                  ('E_robustness_GPa', boundary), ('sigma_allow_MPa', allow),
                                  ('sigma_allow_nominal_MPa', allow)]:
        require(np.allclose([c[key] for c in config['conditions']], expected_values, rtol=0, atol=1e-8),
                f'Thermal decoupling contract changed: {key}')
    require(config['thermal_spec']['nominal_profile'] == 'T177_2024T3'
            and config['thermal_spec']['robustness_boundary_profile'] == 'r_E_robustness'
            and config['thermal_spec']['sigma_allow_decoupled_from_E_scan'], 'Thermal layers changed.')
    require(config['rfa']['structural_damping'] == [0, .01], 'Dual structural damping required.')
    require(config['command']['CommandShape'] == 'pulse'
            and config['command']['appendix_CommandShape'] == 'step', 'Command protocol changed.')
    require(config['controllers'] == dict(inheritance=['C1', 'C2', 'C3', 'C4', 'C4p', 'C5a'],
            screening=['C4', 'C4p', 'C5a'], primary='C5a', optional_stage_b='C5b', budget=64),
            'Controller lineage/budget changed.')
    require(config['aero']['pilot_subdivision'] == 6 and config['aero']['subdivision'] == 7
            and config['gust']['x_ref_basic_m'] == 10., 'GAF / causal gust convention changed.')
    require(config['remote']['profile'] == 'ch5_v2'
            and config['remote']['nodes'] == ['3389', '6002'], 'Isolated dual-node profile required.')
    require(config['screening'] == dict(stage_a_geometry='M00_ref_S', stage_a_subdivision=4,
        stage_b_geometries=['M00_ref_S', 'PF_S_star'], stage_b_subdivision=7, top_count=2,
        ranking=['nominal_feasible_count', 'robustness_stable_feasible_count', 'sensitivity_feasible_count',
                 'J_S_D', 'J_C', 'bare_mass_kg']), 'Pre-registered screening protocol changed.')
    masses = {c['id']: hardware_mass(config, STRUCTURES[c['structure']]) for c in expected}
    require(all(np.isfinite(m) and m <= config['hardware']['mass_struct_max_kg'] for m in masses.values()),
            'Zero-mass-gain gate failed.')
    return masses


def shape_seed(handoff, shape):
    key = 'M00_ref_on_S' if shape == 'M00_ref_S' else (
        'P_F_S_star_knee' if shape == 'PF_S_star' else 'P_M_S_star_knee')
    rows = handoff['strategies'][key]['per_mach']
    if shape.startswith('PM_'):
        mach = float(shape.rsplit('Ma', 1)[1].replace('p', '.'))
        return [r for r in rows if r['Mach'] == mach]
    return rows


def check(config):
    masses = validate_config(config)
    upstream = ROOT / 'output/MA37B_RT_Ch4_Static_Aeroelastic_v2'
    expected = dict(handoff=upstream / 'results_analysis/ch4_to_ch5_rt_handoff_v3.json',
                    source_case=upstream / 'step8_backsubstitution/M00_ref_S',
                    static_surrogate=upstream / 'step5_doe_7d/ch4_static_surrogate.mat',
                    piston_calibration=upstream / 'step9_aero_backsub/results_analysis/stage_b_shape_recalibration.json')
    for key, path in expected.items():
        require(Path(config[key]).resolve() == path and path.exists(), f'Invalid v2 upstream: {key}')
    handoff = read_json(config['handoff'])
    require(handoff['schema'] == 'chapter4_to_chapter5_rt_static_aeroelastic_handoff_v3', 'Need handoff v3.')
    verification = handoff['step9_v2_native_aero_verification']
    require(verification['status'] == 'PASSED' and sum(
        s['retuned_R1_pass_count'] for s in verification['strategies'].values()) == 10, 'Ch4 v2 10/10 verification required.')
    adopted = handoff['adopted_shared_hardware']
    require(list(adopted['x_s_S_star'].values()) == STRUCTURES['S0_v2']
            and adopted['x_w_S_star_m'] == STATIONS[0], 'D3_01 no longer matches D2 hardware.')
    for shape in SHAPES:
        seeds = shape_seed(handoff, shape)
        require(bool(seeds), f'Missing handoff shape {shape}')
        for seed in seeds:
            require(seed['native_mode_symmetry'] == dict(S=6, A=6, MIXED=0), f'Mixed native modes: {shape}')
            if seed['Mach'] >= 8:
                cal, _ = shape_calibration(config, shape, seed['Mach'])
                require(cal['calibrated'] and all(np.isfinite(cal[k]) and cal[k] > 0 for k in ('k_wing', 'k_vtail')),
                        f'Missing shape-specific Fluent calibration: {shape}')
        source = Path(config['source_case']).parent / shape
        for relative in ('structure.bdf', 'aero_sub3/aero.bdf', 'aero_sub3/aero_geometry_cache.npz',
                         'sol103/main_sol103.op2', 'sol103/main_sol103.f06', 'sol103/main_sol103.log',
                         'sol101_2p5g/main_sol101.op2'):
            require((source / relative).is_file(), f'Missing inherited native input: {source / relative}')
    variables = {name for name, _, _ in whosmat(config['static_surrogate'])}
    require({'symmetrized_v2', 'thermal_profile', 'W_rbf', 'G_mass', 'sigma_allow_mpa'} <= variables,
            'Ch4 v2 static MAT contract is incomplete.')
    surrogate = loadmat(config['static_surrogate'], variable_names=['symmetrized_v2', 'thermal_profile'])
    require(bool(surrogate['symmetrized_v2'].item())
            and str(surrogate['thermal_profile'].item()) == 'T177_2024T3', 'Wrong v2 static surrogate.')
    from Nastran.ch5_rt_ase.dual_node_runner import node_specs, validate_node_budget
    for node, spec in node_specs('ch5_v2').items():
        require(spec['remote_root'] == '/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE_v2', 'Wrong remote root.')
        require(spec['max_total_threads'] == (224 if node == '3389' else 68)
                and spec['max_licenses'] == 32, 'Cluster caps changed.')
        if node == '3389':
            require(spec['python_bin'] == '/home/panx/.conda/envs/pyNastran/bin/python', 'Wrong 3389 Python.')
        validate_node_budget(node, 100, 1, max_workers=32, profile='ch5_v2')
    return dict(status='PASS', shapes=7, verified_handoff_cases=10, candidates=12,
                candidate_bare_mass_kg=masses, nominal_profile='T177_2024T3', remote_execution=False)


def mach_tag(mach):
    return str(float(mach)).replace('.', 'p')


def shape_calibration(config, shape, mach):
    if shape == 'M00_ref_S':
        source = Path(config['source_case']).parent / 'step8_backsubstitution_summary.json'
        cal = read_json(source)['native_configs'][shape]['per_mach'][f'Ma{mach_tag(mach)}']['piston_calibration']
    else:
        source = Path(config['piston_calibration'])
        cal = read_json(source)[f'{shape}_Ma{mach_tag(mach)}']['piston_calibration']
    require(cal is not None and cal['calibrated'], f'Missing native calibration for {shape} Ma={mach}.')
    return cal, str(source)


def thermal_scale(frequency, wrbm, condition, robustness=False):
    from Nastran.ch5_rt_ase.modal_basis import thermal_operators
    modulus = condition['E_robustness_GPa' if robustness else 'E_nominal_GPa']
    f, w = thermal_operators(np.asarray(frequency), np.asarray(wrbm), modulus)
    return dict(frequency_Hz=f, wrbm_Nm=w, E_GPa=modulus,
                sigma_allow_MPa=condition['sigma_allow_nominal_MPa'])


def ranking_key(row):
    keys = ('nominal_feasible_count', 'robustness_stable_feasible_count', 'sensitivity_feasible_count')
    for key in keys:
        require(type(row.get(key)) is int and 0 <= row[key] <= 5, f'Invalid Mach count: {key}')
    scores = []
    for key in ('J_S_D', 'J_C', 'bare_mass_kg'):
        if key != 'bare_mass_kg' and row.get(key) is None and row['nominal_feasible_count'] < 5:
            scores.append(float('inf'))
            continue
        require(isinstance(row.get(key), (int, float)) and np.isfinite(row[key]) and row[key] >= 0,
                f'Missing/invalid ranking metric: {key}')
        scores.append(float(row[key]))
    return tuple(-row[k] for k in keys) + tuple(scores)


def rank_candidates(config, records):
    expected = {c['id'] for c in config['hardware']['candidates']}
    require(len(records) == 12 and {r['candidate_id'] for r in records} == expected,
            'All 12 unique Stage A candidates must finish before ranking.')
    require(all(r.get('complete') is True for r in records), 'Incomplete candidate cannot enter Top-2.')
    return sorted(records, key=lambda r: (ranking_key(r), r['candidate_id']))


def route_a_feedback(reference, selected, samples):
    """Constrained discrete feedback; retain a bracket, never extrapolate a boundary."""
    required = ('bare_mass_kg', 'K_A', 'f1_Hz', 'x_w_m')
    for row in [reference, selected, *samples]:
        require(all(k in row and np.isfinite(row[k]) for k in required), 'Incomplete Route-A physics metrics.')
    require(selected.get('nominal_feasible_count') == 5, 'Route-A selected hardware must pass all nominal Mach gates.')
    require(selected['bare_mass_kg'] <= 31665.307232326591 and selected['x_w_m'] in STATIONS,
            'Route-A hardware violates locked constraints.')
    feasible = [r for r in samples if r.get('nominal_feasible_count') == 5]
    failed = [r for r in samples if r.get('nominal_feasible_count', 0) < 5]
    brackets = []
    for a in feasible:
        for b in failed:
            if a.get('structure') == b.get('structure'):
                brackets.append(dict(structure=a.get('structure'), feasible_station_m=a['x_w_m'],
                                     failed_station_m=b['x_w_m'], frequency_bracket_Hz=sorted([a['f1_Hz'], b['f1_Hz']])))
    return dict(delta_m_ASE=selected['bare_mass_kg'] - reference['bare_mass_kg'],
                delta_K_A_ASE=selected['K_A'] - reference['K_A'],
                critical_frequency_station_brackets=brackets,
                boundary_status='DISCRETE_BRACKETS' if brackets else 'NOT_BRACKETED',
                selected_station_m=selected['x_w_m'], selected_f1_Hz=selected['f1_Hz'])


def stage_cases(config, stage):
    if stage == 'd1-d2':
        return [dict(case_id=s, shape=s, candidate_id='D3_01', subdivision=7,
                     machs=([float(s.rsplit('Ma', 1)[1].replace('p', '.'))] if s.startswith('PM_') else list(MACHS)))
                for s in SHAPES]
    candidates = config['hardware']['candidates']
    if stage == 'd3-stage-b':
        ranked = rank_candidates(config, read_json(Path(config['m3_output_dir']) / 'stage_a/results_analysis/ranking.json'))
        candidates = [c for r in ranked[:2] for c in candidates if c['id'] == r['candidate_id']]
    rows = [dict(case_id=c['id'] + '_' + shape, shape=shape, candidate_id=c['id'],
                 subdivision=4 if stage == 'd3-stage-a' else 7, machs=list(MACHS))
            for c in candidates for shape in (('M00_ref_S',) if stage == 'd3-stage-a' else ('M00_ref_S', 'PF_S_star'))]
    if stage == 'd3-stage-b':
        for row in rows:
            if row['candidate_id'] == 'D3_01':
                row['reuse_case_dir'] = str(Path(config['m2_output_dir']) / row['shape'])
            elif row['shape'] == 'M00_ref_S':
                row['reuse_modal_dir'] = str(Path(config['m3_output_dir']) / 'stage_a' / row['case_id'])
    return rows


def stage_root(config, stage):
    return Path(config['m2_output_dir']) if stage == 'd1-d2' else Path(config['m3_output_dir']) / (
        'stage_a' if stage == 'd3-stage-a' else 'stage_b')


def case_config(config, root, row):
    case = root / row['case_id']
    return dict(config, m2_output_dir=str(root), source_case=str(case), output_dir=str(case / 'results_analysis'))


def inherited_hardware(config, shape):
    h = read_json(config['handoff'])
    seed = shape_seed(h, shape)[0]
    adopted = h['adopted_shared_hardware']
    bare_cg = ((np.asarray(seed['native_cg_basic_m']) * seed['native_mass_kg']
                - np.array([STATIONS[0], 0., 0.]) * 4000.) / seed['native_bare_mass_kg']).tolist()
    return dict(x_s=STRUCTURES['S0_v2'], x_w_m=STATIONS[0], bare_mass_kg=seed['native_bare_mass_kg'],
                cg_bare_basic_m=bare_cg,
                total_mass_kg=seed['native_mass_kg'], cg_total_basic_m=seed['native_cg_basic_m'],
                I_total_frd_kg_m2=seed['native_I_frd_kg_m2'],
                inherited_design_bare_mass_kg=adopted['bare_mass_kg'])


def prepare_hardware(config, case, row):
    from Nastran.ch4_structure import build_symmetric_ch4_structure
    from Nastran.ch4_config import BASE_KNEE_BDF
    from Nastran.ch5_rt_ase.d3_hardware import structural_decks
    from Nastran.pynastran_adapter import read_bdf_no_xref, render_bulk_data_lines
    src = Path(config['source_case']).parent / row['shape']
    candidate = next(c for c in config['hardware']['candidates'] if c['id'] == row['candidate_id'])
    spec = dict(x_s=STRUCTURES[candidate['structure']], x_w_m=candidate['x_w_m'])
    metadata = case / 'hardware_mass_properties.json'
    if metadata.is_file():
        truth = read_json(metadata)
        require(all(truth[k] == v for k, v in spec.items()), 'Existing hardware metadata differs.')
        require((case / 'structure.bdf').is_file(), 'Existing metadata has no structure.')
        return truth
    raw = BASE_KNEE_BDF if row['shape'] == 'M00_ref_S' else src / 'structure_sym_raw.bdf'
    with tempfile.TemporaryDirectory(dir=case) as tmp:
        result = build_symmetric_ch4_structure(raw, spec['x_s'], spec['x_w_m'],
            output_path(case / 'structure.bdf'), symmetric_raw_bdf_cache=Path(tmp) / 'raw.bdf',
            mass_ns_kg=config['hardware']['nonstructural_mass_kg'])
    truth = dict(result['mass_properties'], **spec, mount_info=result['mount'],
                 candidate_id=row['candidate_id'], structure=candidate['structure'])
    require(truth['bare_mass_kg'] <= config['hardware']['mass_struct_max_kg'], 'Native zero-mass-gain gate failed.')
    require(result['mount']['support_mirror_closed'] and
            np.allclose(result['mount']['support_frames_x_m'], [spec['x_w_m']], atol=1e-4, rtol=0),
            'Hardware mount must close on the exact real frame.')
    loads = read_bdf_no_xref(src / 'sol101_2p5g/sol101_loads.bdf', punch=True)
    reference_mass = shape_seed(read_json(config['handoff']), row['shape'])[0]['native_mass_kg']
    for cards in loads.loads.values():
        for card in cards:
            require(card.type == 'FORCE', 'Only verified aerodynamic FORCE templates are supported.')
            card.mag *= truth['total_mass_kg'] / reference_mass
    structural_decks(case, result['uses_nsm_19103'], ''.join(render_bulk_data_lines(loads, size=16, is_double=True)))
    write_json(metadata, truth)
    return truth


def prepare_aero(config, case, source, subdivision):
    """Build strictly symmetric 19-patch hinge-aligned CAERO mesh with 2D IPS dedup."""
    directory = output_path(case / f'aero_sub{subdivision}')
    if ((directory / 'aero.bdf').is_file()
            and (directory / 'aero_geometry_cache.npz').is_file()
            and (directory / 'aligned_geometry_validation.json').is_file()):
        return
    from Nastran.ase_elevator import box_geometry
    from Nastran.pynastran_adapter import new_bulk_model, read_bdf_no_xref, render_bulk_data_lines
    from Nastran.ch4_aero_static import _frozen_rudder_hinge, compute_control_downwash
    from Nastran.ch5_rt_ase.aero_gaf import aligned_rudder_downwash, collocation_points
    from Nastran.ch5_rt_ase.m6_symmetric_pipeline import _dedup_spline_nodes_2d, _check_ips_matrix_rcond
    from Nastran.ch5_rt_ase.symmetrize_structure import audit_structure_symmetry
    from scipy.spatial import cKDTree
    require(isinstance(subdivision, int) and 3 <= subdivision <= 8, 'Use aligned refinement levels 3 through 8.')
    old = read_bdf_no_xref(source / 'aero_sub3/aero.bdf', punch=True)
    old_structure = read_bdf_no_xref(source / 'structure.bdf', punch=True)
    structure = read_bdf_no_xref(case / 'structure.bdf', punch=True)
    require(audit_structure_symmetry(structure)['symmetric_ok'], 'Structure mirror audit failed.')
    dependent = {int(r.refgrid) for r in structure.rigid_elements.values()}
    skin_ids = sorted({n for e in structure.elements.values() if 1 <= e.pid <= 12 for n in e.node_ids} - dependent)
    skin_xyz = np.array([structure.nodes[n].xyz for n in skin_ids])
    skin_tree = cKDTree(skin_xyz)
    cache = np.load(source / 'aero_sub3/aero_geometry_cache.npz', allow_pickle=False)
    labels = {int(i): str(c) for i, c in zip(cache['box_ids'].tolist(), cache['components'].tolist())}
    groups, raw_nodes = {}, {}
    for eid, p in old.caeros.items():
        label = labels[eid]
        groups.setdefault(label, []).append(p)
        selected = [s for s in old.splines.values() if s.caero == eid]
        raw_nodes.setdefault(label, set()).update(n for s in selected for n in old.sets[s.setg].ids)
    # Rebind each component's structural node set onto current symmetric structure skin.
    rebound_nodes = {}
    for label, node_ids in raw_nodes.items():
        old_xyz = np.array([old_structure.nodes[int(n)].xyz for n in sorted(node_ids)])
        distances, indices = skin_tree.query(old_xyz)
        require(float(max(distances)) < 1e-6, f'Spline rebinding changes physical stations: {label}')
        rebound_nodes[label] = sorted({skin_ids[int(i)] for i in indices})
    # Exact mirror-averaged rudder hinge axis.
    left_h, la = _frozen_rudder_hinge('l_rudder')
    right_h, ra = _frozen_rudder_hinge('r_rudder')
    reflection = np.array([1., -1., 1.])
    origin = (right_h + left_h * reflection) / 2.
    axis = ra + la * reflection
    axis = axis / np.linalg.norm(axis)

    def envelope(component, y, edge):
        entries = []
        for side in ('l_', 'r_'):
            for p in groups[side + component]:
                for v, chord in ((p.p1, p.x12), (p.p4, p.x43)):
                    entries.append((abs(float(v[1])), float(v[0]) + (float(chord) if edge == 'te' else 0.)))
        entries.sort()
        span_arr = np.array([e[0] for e in entries])
        val_arr = np.array([e[1] for e in entries])
        if y > span_arr[-1]:
            return float(val_arr[-1] + (y - span_arr[-1]) * (val_arr[-1] - val_arr[-3]) / (span_arr[-1] - span_arr[-3]))
        return float(np.interp(y, span_arr, val_arr))

    specs = []
    for label, grp in groups.items():
        if label.endswith(('tail', 'rudder')):
            continue
        for p in grp:
            if label in ('l_wing', 'r_wing'):
                control = groups[label[:2] + 'aileron']
                bounds = [float(v[1]) for q in control for v in (q.p1, q.p4)]
                fractions = sorted(set([0., 1.] + [
                    (y - float(p.p1[1])) / (float(p.p4[1]) - float(p.p1[1]))
                    for y in bounds
                    if 0. < (y - float(p.p1[1])) / (float(p.p4[1]) - float(p.p1[1])) < 1.
                ]))
                for lo, hi in zip(fractions[:-1], fractions[1:]):
                    aa = p.p1 + lo * (p.p4 - p.p1)
                    bb = p.p1 + hi * (p.p4 - p.p1)
                    specs.append((label, aa, bb, float(p.x12 + lo * (p.x43 - p.x12)), float(p.x12 + hi * (p.x43 - p.x12))))
            else:
                specs.append((label, np.array(p.p1, dtype=float), np.array(p.p4, dtype=float), float(p.x12), float(p.x43)))
    root_y = min(abs(float(p.p1[1])) for p in groups['r_tail'])
    outer_y = max(abs(float(v[1])) for p in groups['r_rudder'] for v in (p.p1, p.p4))
    ys = [root_y, float(origin[1]), outer_y]
    for side, sign in (('l_', -1.), ('r_', 1.)):
        def vtail_pt(y, x):
            z = float(origin[2]) + (y - float(origin[1])) * float(axis[2]) / float(axis[1])
            return np.array([x, sign * y, z], dtype=float)
        le = [envelope('tail', y, 'le') for y in ys]
        te = [envelope('rudder', y, 'te') for y in ys]
        hinge = [float(origin[0]) + (y - float(origin[1])) * float(axis[0]) / float(axis[1]) for y in ys]
        specs.extend([
            (side + 'tail', vtail_pt(ys[0], le[0]), vtail_pt(ys[1], le[1]), te[0] - le[0], te[1] - le[1]),
            (side + 'tail', vtail_pt(ys[1], le[1]), vtail_pt(ys[2], le[2]), hinge[1] - le[1], hinge[2] - le[2]),
            (side + 'rudder', vtail_pt(ys[1], hinge[1]), vtail_pt(ys[2], hinge[2]), te[1] - hinge[1], te[2] - hinge[2]),
        ])
    # Exact mirror lookup on symmetric skin for mirror-closed spline node sets.
    mirror_map = {}
    for nid, xyz in zip(skin_ids, skin_xyz):
        d, idx = skin_tree.query(xyz * reflection)
        require(float(d) < 1e-6, 'Skin mirror lookup failed.')
        mirror_map[nid] = skin_ids[int(idx)]
    model = new_bulk_model()
    model.add_paero1(1)
    model.add_aeros(old.aeros.cref, old.aeros.bref, old.aeros.sref, acsid=0, rcsid=0)
    patches, components = [], {}
    next_id = 21000001
    dedup_cache = {}
    for index, (label, a, b, ca, cb) in enumerate(specs):
        if a[1] > b[1]:
            a, b, ca, cb = b, a, cb, ca
        require(min(ca, cb) > 0., 'Negative chord after exact hinge reconstruction.')
        span = float(abs(b[1] - a[1]))
        ns = max(1, int(np.ceil(span / .72)) * subdivision)
        nc = max(1, int(np.ceil(max(ca, cb) / .9)) * subdivision)
        if abs(a[1] + b[1]) < 1e-10 and ns % 2:
            ns += 1
        eid = next_id
        count = ns * nc
        next_id += count
        patch = model.add_caero1(eid, 1, 1, a, ca, b, cb, nspan=ns, nchord=nc)
        # Keep spline node sets strictly mirror-closed and 2D-deduplicated on each CAERO1 plane.
        base_nodes = rebound_nodes[label]
        if label == 'elev':
            left_side = sorted({n if structure.nodes[n].xyz[1] <= 1e-6 else mirror_map[n] for n in base_nodes})
            left_side = [n for n in left_side if abs(float(structure.nodes[n].xyz[1])) < 1e-9
                         or abs(float(structure.nodes[n].xyz[1])) >= config['aero']['ips_dedup_m'] * 0.5]
            dedup_left = _dedup_spline_nodes_2d(patch.p1, patch.p4, left_side, structure, min_2d_dist=config['aero']['ips_dedup_m'])
            ids = sorted(set(dedup_left) | {mirror_map[n] for n in dedup_left})
        elif label.startswith('r_') and ('l_' + label[2:], round(float(abs(a[1])), 4), round(float(abs(b[1])), 4)) in dedup_cache:
            ids = sorted({mirror_map[n] for n in dedup_cache[('l_' + label[2:], round(float(abs(a[1])), 4), round(float(abs(b[1])), 4))]})
        else:
            ids = _dedup_spline_nodes_2d(patch.p1, patch.p4, base_nodes, structure, min_2d_dist=config['aero']['ips_dedup_m'])
            if label.startswith('l_'):
                dedup_cache[(label, round(float(abs(b[1])), 4), round(float(abs(a[1])), 4))] = ids
        distance, rcond = _check_ips_matrix_rcond(patch, ids, structure)
        require(len(ids) >= 3 and distance >= config['aero']['ips_dedup_m'] * .99 and rcond > 1e-14,
                f'Deduplicated IPS spline is singular or duplicate on {label}: dist={distance:.4g}, rcond={rcond:.3e}')
        sid = 24000001 + index
        model.add_set1(sid, ids)
        model.add_spline1(25000001 + index, eid, eid, next_id - 1, sid, dz=0.)
        patches.append(SimpleNamespace(eid=eid, p1=patch.p1, p4=patch.p4, x12=patch.x12,
            x43=patch.x43, component_name=label, box_ids=list(range(eid, next_id))))
        components.update({i: label for i in range(eid, next_id)})
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'aero.bdf').write_text(''.join(render_bulk_data_lines(model, size=16, is_double=True)), encoding='ascii')
    model = read_bdf_no_xref(directory / 'aero.bdf', punch=True)
    caero = SimpleNamespace(patches=patches)
    cref = float(old.aeros.cref)
    d1, d2, ids, _ = compute_control_downwash(caero, model, cref, .75)
    e1, e2, other, _ = compute_control_downwash(caero, model, cref, .95)
    require(ids == other, 'DLM/ZONA51 panel order mismatch.')
    geometry = box_geometry(model)
    corners = np.array([geometry[i]['corners'] for i in ids])
    areas = np.array([geometry[i]['area'] for i in ids])
    normals = np.array([-geometry[i]['normal'] for i in ids])
    comps = np.array([components[i] for i in ids])
    d1, d2 = aligned_rudder_downwash(collocation_points(corners, 'dlm'), normals, comps, cref, origin, axis, d1, d2)
    e1, e2 = aligned_rudder_downwash(collocation_points(corners, 'zona51'), normals, comps, cref, origin, axis, e1, e2)
    old_area = float(cache['areas'].sum())
    area_err = abs(float(areas.sum()) / old_area - 1.)
    require(area_err < .01, f'Aligned lifting area drifted by {area_err:.3%}.')
    for label in ('wing', 'm_wing', 'aileron', 'tail', 'rudder'):
        require(np.isclose(areas[comps == 'l_' + label].sum(), areas[comps == 'r_' + label].sum(), rtol=1e-5),
                'Refined aero area symmetry failed: ' + label)
    np.savez_compressed(directory / 'aero_geometry_cache.npz', box_ids=ids,
        centers=corners.mean(axis=1), normals=normals, areas=areas, components=comps,
        D1JE_dlm=d1, D2JE_dlm=d2, D1JE_z51=e1, D2JE_z51=e2)
    write_json(directory / 'aligned_geometry_validation.json', dict(
        case=case.name, subdivision=subdivision, patch_count=len(patches), box_count=len(ids),
        area_m2=float(areas.sum()), area_relative_error=area_err,
        hinge_origin_right_basic_m=origin.tolist(), hinge_axis_right_basic=axis.tolist(),
        hinge_mirror_adjustment_max_m=float(max(np.linalg.norm(origin - right_h), np.linalg.norm(origin - left_h * reflection))),
        span_target_m=.72 / subdivision, chord_max_target_m=.9 / subdivision))


def recover_modal(config, case, native_source, truth):
    from Nastran.ch5_rt_ase.modal_basis import run
    reference = dict(native_mass_kg=truth['total_mass_kg'], native_cg_basic_m=truth['cg_total_basic_m'],
                     native_I_frd_kg_m2=truth['I_total_frd_kg_m2'])
    out = case / 'results_analysis'
    adapter = out / 'modal_mass_reference.json'
    write_json(adapter, dict(strategies=dict(v2=dict(per_mach=[reference]))))
    summary = run(dict(config, source_case=str(native_source), output_dir=str(out), handoff=str(adapter),
                       handoff_strategy='v2', handoff_condition_index=0))
    require(summary['selected_counts'] == dict(S=6, A=6, MIXED=0), 'Require exactly 6 S / 6 A / 0 MIXED.')
    require(summary['readiness'] == 'PASS', 'Native modal/WRBM recovery failed.')
    packet = {k: v for k, v in loadmat(out / 'modal_basis.mat').items() if not k.startswith('__')}
    packet.update(total_mass_kg=truth['total_mass_kg'], I_frd_kg_m2=truth['I_total_frd_kg_m2'])
    savemat(out / 'modal_basis.mat', packet, do_compression=True)
    return summary


def case_targets(stage, row):
    targets = [(row['subdivision'], mach) for mach in row['machs']]
    if stage == 'd1-d2' and row['case_id'] == 'M00_ref_S':
        targets = [(6, mach) for mach in MACHS[:3]] + targets
    return targets


def gaf_outputs(shard=False):
    return ['native_basis.op4'] + [f'gaf_{i:03d}.op4' for i in range(1, 2 if shard else 29)]


def files_nonempty(directory, names):
    return all((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in names)


def gaf_complete(directory, *, shard=False, require_state=False):
    if not native_complete(directory, 'main_sol145.bdf') or not files_nonempty(directory, gaf_outputs(shard)):
        return False
    if require_state:
        state = directory / 'solver_state.json'
        return state.is_file() and read_json(state).get('status') == 'PASS'
    return True


def task_wave(tasks):
    kinds = set()
    for task in tasks:
        leaf = Path(task['relative_case']).name
        kinds.add('modal_static' if task['deck'] in ('main_sol103.bdf', 'main_sol101.bdf') else
                  'pk' if leaf.startswith('pk') else 'gaf')
    return next(iter(kinds)) if len(kinds) == 1 else 'mixed'


def prepare(config, stage):
    from Nastran.ch5_rt_ase.d3_hardware import prepare_gaf
    from Nastran.ch5_rt_ase.sharded_gaf import prepare_shards
    from Nastran.ch5_rt_ase.pilot_runner import prepare_modal_cases
    root = stage_root(config, stage)
    cases = stage_cases(config, stage)
    tasks = []
    with output_scope(config):
        for row in cases:
            if 'reuse_case_dir' in row:
                reused = output_path(row['reuse_case_dir'])
                truth = read_json(reused / 'hardware_mass_properties.json')
                require(truth['x_s'] == STRUCTURES['S0_v2'] and truth['x_w_m'] == STATIONS[0],
                        'D2 hardware differs from D3_01; cross-hardware GAF reuse forbidden.')
                require(all((reused / (f'gaf_sub7_Ma{mach_tag(m)}' if m <= 4 else f'piston_Ma{mach_tag(m)}')
                             / 'validated_hybrid_packet.mat').is_file() for m in MACHS), 'D2 sub7 packets required for D3_01 reuse.')
                verify_reuse(config, reused)
                row.update(hardware=truth, modal_status='PASS')
                continue
            case = output_path(root / row['case_id'])
            case.mkdir(parents=True, exist_ok=True)
            src = Path(config['source_case']).parent / row['shape']
            if 'reuse_modal_dir' in row:
                previous = output_path(row['reuse_modal_dir'])
                old = read_json(previous / 'hardware_mass_properties.json')
                candidate = next(c for c in config['hardware']['candidates'] if c['id'] == row['candidate_id'])
                require(old['x_s'] == STRUCTURES[candidate['structure']] and old['x_w_m'] == candidate['x_w_m'],
                        'Stage A modal hardware differs from finalist.')
                shutil.copy2(previous / 'structure.bdf', case / 'structure.bdf')
                write_json(case / 'hardware_mass_properties.json', old)
                for leaf in ('sol103', 'sol101'):
                    destination = case / leaf
                    destination.mkdir(exist_ok=True)
                    for file in (previous / leaf).iterdir():
                        if file.is_file() and file.suffix in ('.bdf', '.f06', '.log', '.op2', '.json'):
                            shutil.copy2(file, destination / file.name)
                for name in ('modal_basis.mat', 'modal_baseline_summary.json', 'native_modal_stress.mat'):
                    destination = case / 'results_analysis'
                    destination.mkdir(exist_ok=True)
                    shutil.copy2(previous / 'results_analysis' / name, destination / name)
                for name in ('native_static_checks.json', 'rigid_reference.json'):
                    cached = previous / 'results_analysis' / name
                    if cached.is_file():
                        shutil.copy2(cached, case / 'results_analysis' / name)
            if stage == 'd1-d2':
                modal_tasks = prepare_modal_cases(config, cases=(row['case_id'],))
                truth = inherited_hardware(config, row['shape'])
                write_json(case / 'hardware_mass_properties.json', truth)
                if not native_complete(case / 'sol103', 'main_sol103.bdf'):
                    tasks.extend(modal_tasks)
            else:
                truth = prepare_hardware(config, case, row)
                for leaf, deck in [('sol103', 'main_sol103.bdf'), ('sol101', 'main_sol101.bdf')]:
                    if not native_complete(case / leaf, deck):
                        tasks.append(dict(relative_case=(case / leaf).relative_to(V2_OUTPUT).as_posix(),
                                          deck=deck, required=[Path(deck).with_suffix('.op2').name]))
            targets = case_targets(stage, row)
            for level in sorted({3, *(subdivision for subdivision, _ in targets)}):
                prepare_aero(config, case, src, level)
            modal = case / 'results_analysis/modal_baseline_summary.json'
            row['hardware'] = truth
            row['modal_status'] = ('PENDING_NATIVE' if not modal.is_file()
                or not native_complete(case / 'sol103', 'main_sol103.bdf') else read_json(modal)['readiness'])
            if row['modal_status'] != 'PASS':
                continue
            cfg = case_config(config, root, row)
            for subdivision, mach in targets:
                if mach > 4:
                    continue
                prepare_gaf(cfg, case, mach, subdivision)
                directory = case / f'gaf_sub{subdivision}_Ma{mach_tag(mach)}'
                if subdivision <= 4:
                    if not gaf_complete(directory):
                        tasks.append(dict(relative_case=directory.relative_to(V2_OUTPUT).as_posix(),
                                          deck='main_sol145.bdf', required=gaf_outputs()))
                else:
                    require(subdivision >= 6, 'Only sub4 single decks and sub6/sub7 shards are supported.')
                    for task in prepare_shards(cfg, row['case_id'], mach, subdivision):
                        rel = task['relative_case'].split('/', 1)[1]
                        task['relative_case'] = (root.relative_to(V2_OUTPUT) / rel).as_posix()
                        if not gaf_complete(V2_OUTPUT / task['relative_case'], shard=True):
                            tasks.append(task)
    manifest = dict(schema='ch5_v2_manifest_v1', stage=stage, cases=cases, tasks=tasks,
                    wave=task_wave(tasks), status='PREPARED', remote_profile='ch5_v2')
    write_json(root / 'results_analysis/manifest.json', manifest)
    task_description(config, stage, 'PREPARED')
    return manifest


def verify_reuse(config, case):
    from Nastran.ch5_rt_ase.m2_fit import audit_rfa_cache_entry
    modal = loadmat(case / 'results_analysis/modal_basis.mat')
    require(read_json(case / 'results_analysis/modal_baseline_summary.json')['selected_counts'] == dict(S=6, A=6, MIXED=0),
            'Reuse requires the exact symmetric basis.')
    require((case / 'results_analysis/native_modal_stress.mat').is_file(), 'Reuse requires own stress maps.')
    for mach in MACHS:
        directory = case / (('gaf_sub7_Ma' if mach <= 4 else 'piston_Ma') + mach_tag(mach))
        audit = audit_rfa_cache_entry(directory, config=config, require_training_msp=mach <= 4)
        require(audit['reusable'], f'Unvalidated D2 RFA cannot be reused: {directory}')
        gate = 'RFA_native_PK_validation.json' if mach <= 4 else 'piston_PK_validation.json'
        require(read_json(directory / gate)['status'] == 'PASS', 'D2 native/analytic PK check must pass before reuse.')
        packet = loadmat(directory / 'validated_hybrid_packet.mat')
        ratio = float(packet['E_GPa'].item()) / 70.
        require(np.allclose(packet['frequency_Hz'].ravel(), modal['frequency_Hz'].ravel() * np.sqrt(ratio), rtol=1e-10)
                and np.allclose(packet['wrbm_Nm'], modal['wrbm_Nm'] * ratio, rtol=1e-10),
                'D2 GAF packet and own modal basis differ.')


def mesh_errors(coarse, fine, elastic_transform):
    """Compare mechanical, control and gust blocks in the same modal coordinates."""
    from scipy.interpolate import CubicSpline
    from Nastran.ch5_rt_ase.ms_rfa import block_errors
    transform = np.eye(18)
    transform[6:, 6:] = elastic_transform
    right = np.eye(22)
    right[:18, :18] = transform
    waves = fine['k'][(fine['k'] >= min(coarse['k'])) & (fine['k'] <= max(coarse['k']))]
    require(len(waves) >= 3, 'Mesh comparison needs overlapping physical frequencies.')
    qc = CubicSpline(coarse['k'], coarse['Q'])(waves)
    qf = np.einsum('ab,kbc,cd->kad', transform.T, CubicSpline(fine['k'], fine['Q'])(waves), right)
    errors = block_errors(qc, qf, 18)
    passed = all(e['rms_relative'] < .05 and e['point_max_relative'] < .05 for e in errors.values())
    return dict(status='PASS' if passed else 'FAIL', threshold=.05, blocks=errors)


def stage_b_mesh(config, cases):
    official_path = Path(config['m2_output_dir']) / 'M00_ref_S/results_analysis/mesh_sub6_vs_sub7_summary.json'
    official = read_json(official_path) if official_path.is_file() else dict(status='PENDING_NATIVE_MESH')
    rows = []
    for row in (r for r in cases if r['shape'] == 'M00_ref_S'):
        coarse = Path(config['m3_output_dir']) / 'stage_a' / row['case_id']
        fine = Path(row.get('reuse_case_dir', stage_root(config, 'd3-stage-b') / row['case_id']))
        a = loadmat(coarse / 'results_analysis/modal_basis.mat')
        b = loadmat(fine / 'results_analysis/modal_basis.mat')
        lookup = {int(n): i for i, n in enumerate(b['node_ids'].ravel())}
        require(all(int(n) in lookup for n in a['node_ids'].ravel()), 'Mesh comparison hardware grids differ.')
        bv = b['eigenvectors'][[lookup[int(n)] for n in a['node_ids'].ravel()]].reshape(-1, 12)
        av = a['eigenvectors'].reshape(-1, 12)
        rotation, _, _, _ = np.linalg.lstsq(bv, av, rcond=None)
        require(np.linalg.norm(bv @ rotation - av) / np.linalg.norm(av) < 1e-6,
                'Mesh comparison must use the same physical modal subspace.')
        for mach in MACHS:
            leaf = ('gaf_sub{}_Ma' if mach <= 4 else 'piston_Ma')
            cdir = coarse / (leaf.format(4) + mach_tag(mach))
            fdir = fine / (leaf.format(7) + mach_tag(mach))
            error = mesh_errors(dict(np.load(cdir / 'physical_gaf.npz')), dict(np.load(fdir / 'physical_gaf.npz')), rotation)
            rows.append(dict(candidate_id=row['candidate_id'], mach=mach, **error))
    result = dict(status='PASS' if official['status'] == 'PASS' else 'FAIL',
                  official_mesh_gate=dict(source=str(official_path), status=official['status']),
                  screening_fidelity_audit=dict(
                      status='PASS' if len(rows) == 10 and all(r['status'] == 'PASS' for r in rows) else 'FAIL',
                      role='COARSE_SCREENING_DIAGNOSTIC', levels=[4, 7], geometry='M00_ref_S', cases=rows))
    write_json(stage_root(config, 'd3-stage-b') / 'results_analysis/mesh_validation.json', result)
    return result


def native_complete(directory, deck):
    import re
    stem = Path(deck).stem
    try:
        text = (directory / (stem + '.f06')).read_text(errors='replace')
        log = (directory / (stem + '.log')).read_text(errors='replace')
        return ('END OF JOB' in text and 'USER FATAL' not in text and 'SYSTEM FATAL' not in text
                and bool(re.search(r'Analysis\s+complete\s+0\b', log))
                and (directory / (stem + '.op2')).stat().st_size > 0)
    except OSError:
        return False


def task_description(config, stage, status):
    V2_OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in [config[k] for k in ('output_dir', 'm2_output_dir', 'm3_output_dir', 'm4_output_dir')] + [V2_OUTPUT / 'results_analysis']:
        output_path(path, config).mkdir(parents=True, exist_ok=True)
    (V2_OUTPUT / '任务说明.txt').write_text(
        f'采用任务：MA37B_RT_Ch5_ASE_v2；当前阶段 {stage}；状态 {status}。\n'
        '入口：python -B -m Nastran.ch5_rt_ase.ch5_v2_pipeline；默认 check，只读。\n'
        f'来源交接：{config["handoff"]} -> 七种继承外形与统一硬件。\n'
        f'来源结构：{Path(config["source_case"]).parent} -> 对称结构、原生模态与载荷。\n'
        f'来源校准：{config["piston_calibration"]} -> Ma8/12 区域 piston。\n'
        'm1_modal_baseline：模态基线接口；m2_pilot_and_inheritance：七外形自有 SOL103，sub7；M00 另加 sub6 GAF/PK。\n'
        'm3_hardware_screening/stage_a：12 硬件 M00/sub4；stage_b：Top-2 双几何/sub7。\n'
        'm4_morph_coopt：后续协同接口，本次未参与；results_analysis：跨硬件图表与报告。\n'
        '执行顺序：prepare -> run --run -> run --run --collect -> postprocess -> 重复 prepare/run。\n'
        '网格闸门：M00 sub6/sub7 全部指标严格小于5%；Stage B sub4/sub7 仅作粗筛保真度诊断。\n'
        'RFA RMS<=1%、逐点<=5%，训练MAC>=0.99、MSP增长率相对差<=5%；沿用原生PK与模态匹配校验。\n'
        '收集操作仅下载并汇总状态。\n'
        '热层：T177_2024T3 名义硬门槛；极端热扰动解析缩放，强度独立。\n'
        'CLI 参数：command 可选 check（默认，无写入）、d1-d2-prepare/run/postprocess、d3-stage-a-prepare/run/postprocess、d3-stage-b-prepare/run、d3-report。\n'
        '--config：单个JSON路径，默认 project_config_ch5_rt_ase_v2.json，相对路径以当前工作目录为基准。\n'
        '--run：仅用于run命令，显式授权远端操作，且配置solver_enabled必须为true；省略即拒绝远端操作。\n'
        '--collect：仅用于run命令并须带--run，只回收已准备批次，不隐式后处理；重复回收可复用同波次本地文件。\n'
        '--nodes：一个或多个3389/6002，以空格分隔，默认配置中双节点；提交与回收须使用相同节点选择。\n'
        '--max-workers：单个正整数，每节点并发上限，默认配置32，并受节点线程/32许可限制；6002含GAF时另限10。\n'
        '环境：MA37B_SSH_PASSWORD仅供已授权远端连接；集群路径/能力来自cluster_nodes.json的ch5_v2配置。\n'
        'MATLAB：run_ch5_rt_v2_eval(configPath,manifestOrPath,outputJson)，前两项必填，输出默认空字符串（仅内存返回）。\n'
        'MATLAB选项：Appendix=true（仅Stage B/D5回放step）、OptionalC5b=false（仅Stage B/D5可开启）、ContractOnly=false（只检查协议时true）、ReferenceOnly=false（只生成刚性参考时true）。\n'
        'CaseIndices=[]默认全部工况；可用正整数行向量选择唯一工况序号，独立进程间应互不重叠；Resume=true按输入与协议匹配复用检查点。\n'
        'MergeExistingOutput=false；设true且CaseIndices非空、outputJson已存在时，仅替换指定(case_id,mach)并按manifest顺序保留其余记录；D2尺度严格沿用原normalization，D3重新排名。\n'
        'flight_quality_overrides.ma12：roll_t90_max_s为标量秒（v2配置5.0，省略4.5）；roll_beta_peak_max_deg为标量度（v2配置1.5，省略1.2），只作用于Ma12滚转两项门限。\n'
        'Evaluator/ReferenceBuilder为离线测试函数句柄接口，默认使用物理评价与v2参考构建器；正式计算不覆盖。\n'
        'Stage A/B必须先具备完整D2 eval.json冻结尺度；部分工况输出complete=false，仅全量合并输出可排名。\n'
        'CLI错误退出码2；正常check/prepare/run/postprocess返回0，数值是否通过须读取JSON状态，不能只按退出码判定。\n'
        '报告：results_analysis/Hardware_ASE_Evolution_report.md；其他已有目录本次未参与。\n', encoding='utf-8')


def run_stage(config, stage, *, run=False, collect=False, nodes=None, max_workers=None):
    require(run and config['solver_enabled'], 'Remote operation requires --run AND solver_enabled=true; Phase 1 defaults to disabled.')
    from Nastran.ch5_rt_ase.dual_node_runner import submit_batch, collect_batch
    root = stage_root(config, stage)
    manifest = read_json(root / 'results_analysis/manifest.json')
    tasks = manifest['tasks']
    require(bool(tasks), 'No prepared native tasks.')
    selected_nodes = list(config['remote']['nodes']) if not nodes else list(dict.fromkeys(nodes))
    require(bool(selected_nodes) and all(n in config['remote']['nodes'] for n in selected_nodes),
            'Selected nodes must be a non-empty subset of configured ch5_v2 nodes.')
    workers_limit = int(max_workers) if max_workers is not None else int(config['remote'].get('max_workers', 32))
    wave = task_wave(tasks)
    shards = {node: tasks[i::len(selected_nodes)] for i, node in enumerate(selected_nodes)}
    receipts = []
    for node, shard in shards.items():
        if not shard:
            continue
        if collect:
            receipts.extend(collect_batch(node, V2_OUTPUT, '', shard, profile='ch5_v2'))
        else:
            per_node_limit = min(workers_limit, 10) if node == '6002' and any(task_wave([t]) == 'gaf' for t in shard) else workers_limit
            receipts.append(submit_batch(node, V2_OUTPUT, '', shard, f"{stage.replace('-', '_')}_{wave}",
                smp=1, max_workers=per_node_limit, memory=config['remote']['memory_per_job'],
                timeout_seconds=config['remote']['timeout_seconds'], run=True,
                solver_enabled=config['solver_enabled'], profile='ch5_v2'))
    result = dict(status='COLLECTED' if collect else 'SUBMITTED', wave=wave, nodes=selected_nodes, receipts=receipts)
    if collect:
        counts = {status: 0 for status in ('PASS', 'RUNNING', 'QUEUED', 'FAIL', 'TIMEOUT', 'NOT_STARTED')}
        for receipt in receipts:
            status = receipt.get('status', 'NOT_STARTED')
            counts[status] = counts.get(status, 0) + 1
        result.update(counts=counts, all_pass=len(receipts) == len(tasks) and counts['PASS'] == len(tasks))
    write_json(root / 'results_analysis/remote_status.json', result)
    return result


def extract_stress(modal_source, static_source, case, expected_subcases=5):
    from Nastran.structure_native import _op2
    packet = loadmat(case / 'results_analysis/modal_basis.mat')
    modal = _op2(modal_source / 'sol103/main_sol103.op2', ['stress.ctria3_stress'])
    table = next(iter(modal.op2_results.stress.ctria3_stress.values()))
    indices = [list(table.modes).index(int(m)) for m in packet['mode_ids'].ravel()]
    invariant = np.array([[1., -.5, 0], [0, np.sqrt(.75), 0], [0, 0, np.sqrt(3.)]])
    maps = np.einsum('ab,nbm->nam', invariant, table.data[indices, :, 1:4].transpose(1, 2, 0).astype(float))
    static = _op2(static_source / 'sol101_2p5g/main_sol101.op2', ['stress.ctria3_stress'])
    trims = []
    for _, value in sorted(static.op2_results.stress.ctria3_stress.items()):
        require(np.array_equal(value.element_node, table.element_node), 'Static/modal stress identities differ.')
        trims.append(np.abs(value.data[0, :, 7]).astype(float) / 2.5)
    require(len(trims) == expected_subcases and np.isfinite(maps).all(),
            f'{expected_subcases} finite native stress subcases required, got {len(trims)}.')
    savemat(case / 'results_analysis/native_modal_stress.mat',
        dict(StressTensorMap_E0=maps, TrimVM_by_subcase_Pa=np.array(trims).T,
             element_node=table.element_node, reference_E_GPa=70.), do_compression=True)


def calibrated_piston(config, case, row, mach):
    from Nastran.ch5_rt_ase.aero_gaf import frequency_plan, read_panel_geometry
    from Nastran.ch5_rt_ase.piston_unsteady import static_from_chapter4, apply_fluent_piston_calibration, unsteady_piston
    from Nastran.pynastran_adapter import read_bdf_no_xref
    packet = loadmat(case / 'results_analysis/modal_basis.mat')
    model = read_bdf_no_xref(case / 'structure.bdf', punch=True)
    ids = sorted({n for e in model.elements.values() if 1 <= e.pid <= 12 for n in e.node_ids})
    lookup = {int(n): i for i, n in enumerate(packet['node_ids'].ravel())}
    xyz = np.array([model.nodes[n].xyz for n in ids])
    phi = packet['eigenvectors'][[lookup[n] for n in ids], :3, :]
    cfg = dict(config, source_case=str(case))
    geometry = read_panel_geometry(cfg, row['subdivision'])
    cal, calibration_source = shape_calibration(config, row['shape'], mach)
    references = read_json(case / 'results_analysis/rigid_reference.json')['rows']
    reference = next(r for r in references if r['mach'] == mach)
    static = static_from_chapter4(cfg, geometry['points_zona51'], geometry['normals'], geometry['areas'],
        geometry['components'], phi, xyz, packet['cg_basic_m'].ravel(), geometry['D1JE_z51'],
        mach=mach, alpha_ref_rad=np.deg2rad(reference['trim_alpha_deg']))
    condition = next(c for c in config['conditions'] if c['mach'] == mach)
    # Regional coefficients stay fixed as hardware CG moves; transfer the target moments with the operator.
    from Nastran.ch5_rt_ase.piston_unsteady import VTAIL_COMPONENTS
    factors = np.where(np.isin(geometry['components'], list(VTAIL_COMPONENTS)), cal['k_vtail'], cal['k_wing'])
    target = (static['h_all'].T * (static['dcp_net_da'] * geometry['areas'] * factors)[None, :]) @ static['alpha_all']
    static, audit = apply_fluent_piston_calibration(static, geometry['components'], geometry['areas'],
        condition['q_nom_Pa'], condition['q_nom_Pa'] * target[3:6, 18:21])
    require(np.allclose([audit['k_wing'], audit['k_vtail']], [cal['k_wing'], cal['k_vtail']], rtol=1e-8),
            'Regional calibration changed during hardware CG transfer.')
    cref = read_bdf_no_xref(case / f'aero_sub{row["subdivision"]}/aero.bdf', punch=True).aeros.cref
    frequency = packet['frequency_Hz'].ravel() * np.sqrt(condition['E_GPa'] / 70.)
    k, roles = frequency_plan(max(.001, .2 * np.pi * min(frequency) * cref / condition['speed_m_s']),
                              max(.2, 1.5 * np.pi * max(frequency) * cref / condition['speed_m_s']))
    centers = geometry['points_zona51']
    require(centers[:, 0].min() >= 10., 'Noncausal gust reference.')
    q = unsteady_piston(static, centers, geometry['normals'], geometry['areas'], k, cref, 10.)
    zero = unsteady_piston(static, centers, geometry['normals'], geometry['areas'], [0.], cref, 10.)[0].real
    require(np.allclose(zero[:, :21], static['Q_phys'], rtol=1e-10, atol=1e-10), 'Piston static identity failed.')
    mass = np.eye(18)
    mass[:6, :6] = packet['native_to_physical_rigid'].T @ packet['native_to_physical_rigid']
    stiff = np.zeros((18, 18))
    stiff[6:, 6:] = np.diag((2 * np.pi * packet['frequency_Hz'].ravel()) ** 2)
    directory = case / f'piston_Ma{mach_tag(mach)}'
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory / 'physical_gaf.npz', k=k, roles=roles, Q=q, Q0=zero,
        M_phys=mass, K_phys_E0=stiff, mach=mach, cref_m=cref, x_ref_basic_m=10., is_causal_gust_reference=True)
    write_json(directory / 'piston_calibration.json', dict(source=calibration_source,
        shape=row['shape'], source_k_wing=cal['k_wing'], source_k_vtail=cal['k_vtail'], **audit))


def prepare_rigid_reference(config, case, row):
    """Local MATLAB only: trim each hardware before high-Mach linearization."""
    import subprocess
    target = case / 'results_analysis/rigid_reference.json'
    if target.is_file():
        data = read_json(target)
        cached_hw, curr_hw = data.get('hardware', {}), row['hardware']
        keys = ('x_s', 'x_w_m', 'bare_mass_kg', 'total_mass_kg', 'cg_total_basic_m', 'I_total_frd_kg_m2')
        same = all(k in cached_hw and k in curr_hw and np.allclose(cached_hw[k], curr_hw[k], rtol=1e-10, atol=1e-10) for k in keys)
        require(same, 'Cached rigid reference belongs to different hardware.')
        return
    source = case / 'results_analysis/reference_input.json'
    cases = [dict(row, mach=mach, modal_path=str(case / 'results_analysis/modal_basis.mat')) for mach in row['machs']]
    write_json(source, dict(schema='ch5_v2_eval_input_v1', stage='d1-d2', cases=cases))
    matlab = shutil.which('matlab') or 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe'
    quote = lambda path: str(path).replace("'", "''")
    expression = (f"addpath('{quote(ROOT / 'matlab')}'); setup_aeroctrlstruc(); "
        f"run_ch5_rt_v2_eval('{quote(config.get('_config_path', V2_CONFIG))}','{quote(source)}','{quote(target)}',ReferenceOnly=true);")
    with (case / 'results_analysis/reference_matlab.log').open('w', encoding='utf-8') as stream:
        process = subprocess.run([matlab, '-batch', expression], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    require(process.returncode == 0 and target.is_file(), 'Offline rigid reference assembly failed; see reference_matlab.log.')


def pk_complete(replay, directory):
    if not native_complete(replay, 'main_sol145.bdf'):
        return False
    gaf_state, pk_state = directory / 'solver_state.json', replay / 'solver_state.json'
    if gaf_state.is_file() and pk_state.is_file():
        gaf_epoch = read_json(gaf_state).get('started_epoch')
        pk_epoch = read_json(pk_state).get('started_epoch')
        if gaf_epoch is not None and pk_epoch is not None:
            return float(pk_epoch) >= float(gaf_epoch)
    return True


def recovery_cached(case, hardware):
    """Reuse accepted own-hardware recovery only while native inputs are unchanged."""
    summary_path = case / 'results_analysis/modal_baseline_summary.json'
    basis_path = case / 'results_analysis/modal_basis.mat'
    try:
        newest = max((case / 'structure.bdf').stat().st_mtime_ns,
                     (case / 'sol103/main_sol103.op2').stat().st_mtime_ns)
        if min(summary_path.stat().st_mtime_ns, basis_path.stat().st_mtime_ns) < newest:
            return False
        summary = read_json(summary_path)
        if (summary['readiness'] != 'PASS' or summary['selected_counts'] != dict(S=6, A=6, MIXED=0)
                or summary['wrbm']['status'] != 'PASS'):
            return False
        basis = loadmat(basis_path, variable_names=['native_basis_valid', 'wrbm_native_valid',
            'total_mass_kg', 'cg_basic_m', 'I_frd_kg_m2'])
        return (bool(basis['native_basis_valid'].item()) and bool(basis['wrbm_native_valid'].item())
                and np.allclose(basis['total_mass_kg'].item(), hardware['total_mass_kg'], rtol=1e-10)
                and np.allclose(basis['cg_basic_m'].ravel(), hardware['cg_total_basic_m'], rtol=1e-10, atol=1e-10)
                and np.allclose(basis['I_frd_kg_m2'], hardware['I_total_frd_kg_m2'], rtol=1e-10, atol=1e-8))
    except (OSError, ValueError, KeyError):
        return False


def stress_recovery_cached(case, static_source, expected_subcases):
    target = case / 'results_analysis/native_modal_stress.mat'
    try:
        newest = max(p.stat().st_mtime_ns for p in (case / 'sol103/main_sol103.op2',
            case / 'results_analysis/modal_basis.mat', static_source))
        if target.stat().st_mtime_ns < newest:
            return False
        packet = loadmat(target, variable_names=['TrimVM_by_subcase_Pa', 'reference_E_GPa'])
        return (packet['TrimVM_by_subcase_Pa'].shape[1] == expected_subcases
                and np.isfinite(packet['TrimVM_by_subcase_Pa']).all()
                and packet['reference_E_GPa'].item() == 70.)
    except (OSError, ValueError, KeyError):
        return False


def invalidate_geometry_fit(case, directory, subdivision):
    """A fit predating its mesh or physical samples cannot certify current inputs."""
    validation = directory / 'rfa_final_validation.json'
    inputs = (case / f'aero_sub{subdivision}/aero_geometry_cache.npz',
              directory / 'physical_gaf.npz', directory / 'gust_training_kernel.npz')
    if not (validation.is_file() and any(p.is_file() and
            validation.stat().st_mtime_ns < p.stat().st_mtime_ns for p in inputs)):
        return
    directory = output_path(directory, {'schema': 'ch5_rt_ase_v2'})
    for name in ('rfa_holdout_validation.json', 'rfa_final_validation.json', 'ms_holdout_selected.npz',
                 'validated_hybrid_packet.mat', 'validated_state_zeta00.mat', 'validated_state_zeta01.mat',
                 'RFA_native_PK_validation.json', 'piston_PK_validation.json'):
        (directory / name).unlink(missing_ok=True)


def postprocess(config, stage):
    from Nastran.ch5_rt_ase.sharded_gaf import assemble_shards
    from Nastran.ch5_rt_ase.m2_fit import fit_case, finalize_case
    from Nastran.ch5_rt_ase.postprocess import prepare_pk_replay, native_samples, validate_physical_gaf
    from Nastran.ch5_rt_ase.native_checks import validate_replay, rfa_native_pk, piston_pk_check, mesh_comparison
    root = stage_root(config, stage)
    evaluated = root / 'results_analysis/eval.json'
    if stage == 'd3-stage-a' and evaluated.is_file():
        evaluation = read_json(evaluated)
        require(evaluation['complete'], 'All Stage A evaluations must finish before ranking.')
        ranked = rank_candidates(config, evaluation['ranking'])
        write_json(root / 'results_analysis/ranking.json', ranked)
        return dict(status='RANKED', top_two=[r['candidate_id'] for r in ranked[:2]])
    manifest = read_json(root / 'results_analysis/manifest.json')
    statuses, eval_cases, pending_tasks = [], [], []
    mesh_pk_pass = set()
    mesh_cfg = None
    with output_scope(config):
        for row in manifest['cases']:
            if 'reuse_case_dir' in row:
                reused = output_path(row['reuse_case_dir'])
                for mach in row['machs']:
                    directory = reused / (('gaf_sub7_Ma' if mach <= 4 else 'piston_Ma') + mach_tag(mach))
                    eval_cases.append(dict(row, mach=mach, case_dir=str(reused),
                        packet_path=str(directory / 'validated_hybrid_packet.mat'),
                        stress_path=str(reused / 'results_analysis/native_modal_stress.mat'),
                        modal_path=str(reused / 'results_analysis/modal_basis.mat')))
                continue
            case = root / row['case_id']
            if not native_complete(case / 'sol103', 'main_sol103.bdf'):
                statuses.append(dict(case_id=row['case_id'], status='PENDING_NATIVE_MODAL'))
                continue
            if not recovery_cached(case, row['hardware']):
                recover_modal(config, case, case, row['hardware'])
            if stage != 'd1-d2':
                from Nastran.ch5_rt_ase.d3_hardware import static_checks
                check_path = case / 'results_analysis/native_static_checks.json'
                stress_path = case / 'results_analysis/native_modal_stress.mat'
                cached = (check_path.is_file() and stress_path.is_file()
                          and stress_recovery_cached(case, case / 'sol101/main_sol101.op2', 5)
                          and check_path.stat().st_mtime_ns >= (case / 'sol101/main_sol101.op2').stat().st_mtime_ns)
                statics = read_json(check_path) if cached else static_checks(config, case)
                require(statics['status'] == 'PASS', 'Own-hardware native static/WRBM closure failed.')
            else:
                src = Path(config['source_case']).parent / row['shape']
                if not stress_recovery_cached(case, src / 'sol101_2p5g/main_sol101.op2', len(row['machs'])):
                    extract_stress(modal_source=case, static_source=src, case=case, expected_subcases=len(row['machs']))
            prepare_rigid_reference(config, case, row)
            cfg = case_config(config, root, row)
            if stage == 'd1-d2' and row['case_id'] == 'M00_ref_S':
                mesh_cfg = cfg
            for subdivision, mach in case_targets(stage, row):
                directory = case / ((f'gaf_sub{subdivision}_Ma' if mach <= 4 else 'piston_Ma') + mach_tag(mach))
                state = dict(case_id=row['case_id'], mach=mach, subdivision=subdivision, status='PENDING_GAF')
                statuses.append(state)
                if mach <= 4:
                    if subdivision >= 6:
                        shards = directory.parent / (directory.name + '_shards')
                        if not all(gaf_complete(shards / f'k{i:02d}', shard=True, require_state=True)
                                   for i in range(1, 29)):
                            continue
                        shard_states = [read_json(shards / f'k{i:02d}/solver_state.json') for i in range(1, 29)]
                        audit_path = directory / 'sharded_assembly_audit.json'
                        state_path = directory / 'solver_state.json'
                        cached_ok = (
                            (directory / 'physical_gaf.npz').is_file()
                            and audit_path.is_file()
                            and state_path.is_file()
                            and read_json(audit_path).get('status') == 'PASS'
                            and read_json(state_path).get('finished_epoch') == max(float(s.get('finished_epoch', 0.)) for s in shard_states)
                        )
                        if not cached_ok:
                            assembled = assemble_shards(cfg, row['case_id'], mach, subdivision)
                            write_json(state_path, {k: v for k, v in assembled.items() if k != 'validation'})
                    else:
                        if not gaf_complete(directory):
                            continue
                        val_path = directory / 'physical_gaf_validation.json'
                        cached_ok = (
                            (directory / 'physical_gaf.npz').is_file()
                            and val_path.is_file()
                            and read_json(val_path).get('status') == 'PASS'
                            and val_path.stat().st_mtime_ns >= (directory / 'main_sol145.op2').stat().st_mtime_ns
                        )
                        if not cached_ok:
                            native_samples(cfg, row['case_id'], directory)
                            physical = validate_physical_gaf(directory)
                            if physical['status'] != 'PASS':
                                state['status'] = physical['status']
                                continue
                else:
                    source_paths = [case / f'aero_sub{subdivision}/aero.bdf',
                        case / f'aero_sub{subdivision}/aero_geometry_cache.npz',
                        case / 'results_analysis/modal_basis.mat', case / 'results_analysis/rigid_reference.json',
                        Path(shape_calibration(config, row['shape'], mach)[1])]
                    data_path = directory / 'physical_gaf.npz'
                    calibration_path = directory / 'piston_calibration.json'
                    cached = (data_path.is_file() and calibration_path.is_file()
                              and data_path.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in source_paths))
                    if not cached:
                        calibrated_piston(config, case, row, mach)
                mesh_only = subdivision != row['subdivision']
                if not mesh_only:
                    invalidate_geometry_fit(case, directory, subdivision)
                    hold = fit_case(directory, True, cfg, ranks=tuple(config['rfa']['lag_counts']))
                    state['status'] = hold['status']
                    if hold['status'] != 'HOLDOUT_PASS_PENDING_FINAL_BLIND':
                        continue
                    final = finalize_case(cfg, directory)
                    state['status'] = final['status']
                    if final['status'] != 'PASS':
                        continue
                if mach <= 4:
                    replay = case / f'pk_sub{subdivision}_Ma{mach_tag(mach)}'
                    if not pk_complete(replay, directory):
                        replay_task = prepare_pk_replay(cfg, row['case_id'], mach, subdivision)
                        pending_tasks.append(dict(replay_task, relative_case=replay.relative_to(V2_OUTPUT).as_posix()))
                        state['status'] = 'PENDING_NATIVE_PK'
                        continue
                    pk = validate_replay(cfg, replay)
                    if not mesh_only:
                        pk = rfa_native_pk(cfg, directory, subdivision)
                else:
                    pk = piston_pk_check(cfg, directory)
                state['status'] = pk['status']
                if pk['status'] == 'PASS':
                    if stage == 'd1-d2' and row['case_id'] == 'M00_ref_S' and mach <= 4:
                        mesh_pk_pass.add((subdivision, mach))
                    if subdivision == row['subdivision']:
                        eval_cases.append(dict(row, mach=mach, case_dir=str(case), packet_path=str(directory / 'validated_hybrid_packet.mat'),
                            stress_path=str(case / 'results_analysis/native_modal_stress.mat'),
                            modal_path=str(case / 'results_analysis/modal_basis.mat')))
    if pending_tasks:
        manifest['tasks'] = pending_tasks
        manifest['wave'] = task_wave(pending_tasks)
        write_json(root / 'results_analysis/manifest.json', manifest)
    mesh_pass = True
    if stage == 'd1-d2':
        complete = {(level, mach) for level in (6, 7) for mach in MACHS[:3]} <= mesh_pk_pass
        mesh_rows = [mesh_comparison(mesh_cfg, mach, levels=(6, 7)) for mach in MACHS[:3]] if complete else []
        mesh = dict(status=('PASS' if all(r['status'] == 'PASS' for r in mesh_rows) else 'FAIL')
                    if complete else 'PENDING_NATIVE_MESH', levels=[6, 7], cases=mesh_rows)
        write_json(root / 'M00_ref_S/results_analysis/mesh_sub6_vs_sub7_summary.json', mesh)
        mesh_pass = mesh['status'] != 'FAIL'
        if mesh['status'] != 'PASS' or len(eval_cases) != 15:
            eval_cases = []
    if stage == 'd3-stage-b' and len(eval_cases) == 20:
        mesh_pass = stage_b_mesh(config, manifest['cases'])['status'] == 'PASS'
    if not mesh_pass:
        eval_cases = []
    write_json(root / 'results_analysis/evaluator_input.json',
               dict(schema='ch5_v2_eval_input_v1', stage=stage, cases=eval_cases))
    result = dict(status='READY_MATLAB' if len(eval_cases) == sum(len(r['machs']) for r in manifest['cases'])
                  else 'MESH_FAILED' if not mesh_pass else 'PENDING_OR_FAILED_NATIVE', cases=statuses)
    write_json(root / 'results_analysis/analysis_summary.json', result)
    return result


def report(config):
    """Generate the evolution map only from complete, actually evaluated records."""
    root = Path(config['m3_output_dir'])
    evaluation = read_json(root / 'stage_a/results_analysis/eval.json')
    ranked = rank_candidates(config, evaluation['ranking'])
    write_json(root / 'stage_a/results_analysis/ranking.json', ranked)
    stage_b_path = root / 'stage_b/results_analysis/eval.json'
    if not stage_b_path.is_file():
        if not (root / 'stage_b/results_analysis/manifest.json').is_file():
            return dict(status='PENDING_STAGE_B_PREPARE', top_two=[r['candidate_id'] for r in ranked[:2]])
        return postprocess(config, 'd3-stage-b')
    stage_b = read_json(stage_b_path)
    require(stage_b['complete'], 'Stage B evaluation must finish before publication reporting.')
    finalists = stage_b['ranking']
    require(len(finalists) == 2 and {r['candidate_id'] for r in finalists} == {r['candidate_id'] for r in ranked[:2]}
            and all(r['complete'] for r in finalists), 'Stage B must evaluate both pre-registered finalists.')
    finalists = sorted(finalists, key=ranking_key)
    selected = finalists[0]
    reference = next(r for r in ranked if r['candidate_id'] == 'D3_01')
    if selected['nominal_feasible_count'] == 5:
        same_geometry = dict(selected, K_A=selected['K_A_by_geometry']['M00_ref_S'])
        feedback = route_a_feedback(reference, same_geometry, ranked)
        feedback['comparison_geometry'] = 'M00_ref_S'
    else:
        feedback = dict(boundary_status='NO_NOMINAL_FEASIBLE_FINALIST', delta_m_ASE=None, delta_K_A_ASE=None)
    from Nastran.ch5_rt_ase.ch5_v2_report import render_report
    summary = render_report(config, ranked, finalists, feedback)
    task_description(config, 'd3-report', summary['status'])
    with (V2_OUTPUT / '任务说明.txt').open('a', encoding='utf-8') as stream:
        stream.write(f'本轮收官：D1/D2 15 工况、Stage A 60 工况、Stage B 20 工况；状态 {summary["status"]}。\n'
                     f'预注册入围：{", ".join(r["candidate_id"] for r in ranked[:2])}；'
                     f'硬件锁定：{summary["hardware_lock"]["candidate_id"]}。\n'
                     '控制评价顺序：D2 冻结尺度 -> Stage A 预注册排序 -> Stage B 双几何精核与 pulse/step 附录 -> Route-A 反馈。\n'
                     '本轮止于 D3；m4_morph_coopt 及 D4–D6 未参与。\n')
    return dict(status=summary['status'], route_a=feedback, selected_candidate_id=summary['hardware_lock']['candidate_id'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ('check', 'd1-d2-prepare', 'd1-d2-run', 'd1-d2-postprocess', 'd3-stage-a-prepare',
                'd3-stage-a-run', 'd3-stage-a-postprocess', 'd3-stage-b-prepare', 'd3-stage-b-run', 'd3-report')
    parser.add_argument('command', nargs='?', default='check', choices=commands, help='Single stage action; default check, no writes.')
    parser.add_argument('--config', type=Path, default=V2_CONFIG, help='One v2 JSON file; repository-relative or absolute.')
    parser.add_argument('--run', action='store_true', help='Explicit remote authorization; also requires solver_enabled=true.')
    parser.add_argument('--collect', action='store_true', help='Only with a run command and --run: collect that prepared batch.')
    parser.add_argument('--nodes', nargs='+', choices=('3389', '6002'), default=None, help='Optional subset of configured ch5_v2 nodes for run/collect.')
    parser.add_argument('--max-workers', type=int, default=None, help='Optional per-node concurrency cap (config default); 6002 GAF is bounded to 10.')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        validate_config(config)
        require(not args.collect or args.command.endswith('-run'), '--collect is valid only for a run command.')
        require(not args.run or args.command.endswith('-run'), '--run is valid only for a run command.')
        require(args.nodes is None or args.command.endswith('-run'), '--nodes is valid only for a run command.')
        require(args.max_workers is None or args.command.endswith('-run'), '--max-workers is valid only for a run command.')
        if args.command == 'check':
            result = check(config)
        elif args.command == 'd3-report':
            result = report(config)
        else:
            stage, action = args.command.rsplit('-', 1)
            if action == 'run':
                result = run_stage(config, stage, run=args.run, collect=args.collect, nodes=args.nodes, max_workers=args.max_workers)
            elif action == 'prepare':
                check(config)
                result = prepare(config, stage)
            else:
                result = postprocess(config, stage)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError) as error:
        print(json.dumps(dict(status='ERROR', reason=str(error)), ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
