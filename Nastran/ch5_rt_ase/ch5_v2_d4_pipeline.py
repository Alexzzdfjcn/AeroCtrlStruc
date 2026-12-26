"""Isolated milestone 1 dispatcher; check is read-only, remote actions fail closed.

See --help and the stage-local 任务说明.txt written by prepare for parameters.
No D5 solver entry exists. Existing D1–D3 results are read-only inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from Nastran.ch5_rt_ase import ch5_v2_pipeline as base
from Nastran.ch5_rt_ase.config import ROOT, V2_CONFIG, V2_OUTPUT, load_config, output_scope, require

PRECHECK = V2_OUTPUT / 'm3_hardware_screening/stage_b_d302_precheck'
D4 = V2_OUTPUT / 'm4_morph_coopt'
CH4 = ROOT / 'output/MA37B_RT_Ch4_Static_Aeroelastic_v2'
BASELINE = V2_OUTPUT / 'm3_hardware_screening/stage_a/D3_02_M00_ref_S'
WORKSPACE = '/home/panx/Documents/Nastran/workspace/AeroCtrlStruc_ch5_v2'
LAGS = [12, 16, 20, 24, 28, 32, 36]
MACHS = (.6, 1.4, 4., 8., 12.)
HOLDOUTS = (3, 31, 36, 60)
XS = [.7892707702237618, .5138487927483933, .6306157226573814, .7882172598238828]
TRUTHS = (CH4 / 'results_analysis/ch4_to_ch5_rt_handoff_v3.json',
          CH4 / 'step5_doe_7d/ch4_static_surrogate.mat',
          CH4 / 'step9_aero_backsub/results_analysis/step9_stage_b_matlab_input.json',
          ROOT / 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat')


def guard(path):
    path = Path(path).resolve()
    require(any(path == root.resolve() or root.resolve() in path.parents for root in (PRECHECK, D4)),
            'Milestone 1 output escapes its two isolated roots.')
    return path


def write_json(path, value):
    def clean(v):
        if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, np.ndarray)): return [clean(x) for x in v]
        if isinstance(v, np.integer): return int(v)
        if isinstance(v, np.bool_): return bool(v)
        if isinstance(v, (float, np.floating)): return float(v) if np.isfinite(v) else None
        if isinstance(v, Path): return str(v)
        return v
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    if path.parent.name == 'results_analysis': catalog(path.parent)


def catalog(folder):
    notes = {'manifest.json': '构型、来源及当前原生任务波次',
        'evaluator_input.json': '通过原生验收的五马赫输入；路径、硬件和训练/双盲拆分',
        'analysis_summary.json': '实际验收状态及简短失败原因', 'eval.json': '控制器评价、热层与阻尼重放、十三项指标',
        'D4_surrogate_model.npz': '仅训练样本拟合的锁定 RBF 模型及 LOOCV 选择',
        'D4_surrogate_validation.json': '独立双盲一次解封的误差和有限比较数量',
        'D4_blind_metric_errors.csv': '双盲逐构型/马赫/控制器误差；归一化尺度为训练标准差',
        'D4_usable_domain_and_coopt.json': '凸包内可用体积分数、三目标膝点和完整裕度',
        'd5_backsub_plan.json': '固定、逐马赫与边界候选；仅回代输入计划',
        'D4_domain_grid.npz': '三维网格坐标（度、度、毫米）与十三指标预测矩阵',
        'D302_comparison.json': 'D3_02 与既有 D3_08/D3_12 同台对比及防雷门控',
        'D302_comparison.csv': '上述对比逐行数值；动态目标无量纲',
        'mesh_validation.json': '官方末两档网格门控及 sub4/sub7 粗筛诊断'}
    lines = [name + '：' + note + '。' for name, note in notes.items() if (folder / name).is_file()]
    if any(folder.glob('eval_case_*.mat')): lines.append('eval_case_*.mat：独立工况检查点，包含协议与输入匹配条件。')
    if any(folder.glob('*.png')): lines.append('PNG/PDF：300 DPI 可用域、三目标收益与双盲精度图；单位见图轴。')
    if any(folder.glob('*report.md')): lines.append('*report.md：当前阶段中文分析报告，VNote LaTeX 格式。')
    guard(folder / '文件说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def stage_root(stage):
    require(stage in ('d302-precheck', 'd4'), 'Unknown milestone stage.')
    return PRECHECK if stage == 'd302-precheck' else D4


def morph_coordinates(seed):
    return [seed['x_m'][k] for k in ('m_wing_SF_deg', 'm_wing_TW_deg', 'm_wing_HL')]


def plan(config, stage):
    root = stage_root(stage)
    handoff = base.read_json(config['handoff'])
    rows = []
    if stage == 'd302-precheck':
        for shape in ('M00_ref_S', 'PF_S_star'):
            src = CH4 / 'step8_backsubstitution' / shape
            seed = base.shape_seed(handoff, shape)[0]
            rows.append(dict(shape=shape, split='precheck', x_m=morph_coordinates(seed),
                source_raw=str(CH4 / 'sym_raw_cache/M00_ref_sym_raw.bdf' if shape == 'M00_ref_S' else src / 'structure_sym_raw.bdf'), source_structure=str(src / 'structure.bdf'),
                source_aero=str(src / 'aero_sub3'), source_loads=str(src / 'sol101_2p5g/sol101_loads.bdf'),
                source_mass_kg=seed['native_mass_kg'], reuse_modal_dir=str(BASELINE) if shape == 'M00_ref_S' else ''))
    else:
        doe = base.read_json(CH4 / 'step5_doe_7d/ch4_doe120_plan.json')
        require(tuple(doe['holdout_morph_ids']) == HOLDOUTS and len(doe['train_morph_ids']) == 20,
                'Frozen independent 20/4 DOE split changed.')
        meta = base.read_json(CH4 / 'step5_doe_7d/doe120_sample_meta.json')
        for morph in doe['train_morph_ids'] + doe['holdout_morph_ids']:
            sample = next(s for s in doe['samples'] if s['morph_id'] == morph)
            shape, sid = sample['morph_case'], sample['sample_id']
            src = CH4 / 'step5_doe_7d/samples' / sid
            row = dict(shape=shape, morph_id=morph, split='blind' if morph in HOLDOUTS else 'train', x_m=sample['x_m'],
                source_raw=str(CH4 / 'sym_raw_cache' / (shape + '_sym_raw.bdf')),
                source_structure=str(src / 'structure.bdf'), source_aero=str(CH4 / 'step5_doe_7d/shapes' / shape / 'aero_sub3'),
                source_loads=str(src / 'sol101_2p5g/sol101_loads.bdf'),
                source_mass_kg=meta[sid]['mass_properties']['total_mass_kg'])
            if morph == 0: row['reuse_case_dir'] = str(BASELINE)
            rows.append(row)
        for shape in ('PF_S_star', *('PM_S_star_Ma' + base.mach_tag(m) for m in MACHS)):
            seed = base.shape_seed(handoff, shape)[0]
            src = CH4 / 'step8_backsubstitution' / shape
            rows.append(dict(shape=shape, split='train_anchor', x_m=morph_coordinates(seed),
                source_raw=str(src / 'structure_sym_raw.bdf'), source_structure=str(src / 'structure.bdf'),
                source_aero=str(src / 'aero_sub3'), source_loads=str(src / 'sol101_2p5g/sol101_loads.bdf'),
                source_mass_kg=seed['native_mass_kg'], generate_five_loads=shape.startswith('PM_')))
    for row in rows:
        row.update(candidate_id='D3_02', structure='S0_v2', x_s=XS, x_w_m=7.5395,
                   case_id='D3_02_' + row['shape'], machs=list(MACHS), subdivision=7 if stage == 'd302-precheck' else 4)
        row['case_dir'] = str(root / row['case_id'])
    require(len({r['shape'] for r in rows}) == len(rows), 'Duplicate geometry.')
    if stage == 'd4':
        require(len(rows) == 30 and sum(r['split'] != 'blind' for r in rows) == 26, 'Require 26 training / four blind shapes.')
    return rows


def check(config):
    base.check(config)
    validate_fit_contract(config)
    require(not config['solver_enabled'], 'Offline milestone check requires solver_enabled=false.')
    for path in TRUTHS:
        require(path.is_file(), f'Missing truth: {path}')
    for stage in ('d302-precheck', 'd4'):
        for row in plan(config, stage):
            for key in ('source_raw', 'source_structure', 'source_loads'):
                require(Path(row[key]).is_file(), f'Missing {key}: {row[key]}')
            for name in ('aero.bdf', 'aero_geometry_cache.npz'):
                require((Path(row['source_aero']) / name).is_file(), f'Missing aerodynamic source: {row["shape"]}')
    require(base.read_json(BASELINE / 'results_analysis/modal_baseline_summary.json')['selected_counts'] == dict(S=6, A=6, MIXED=0),
            'D3_02 reference modal parity changed.')
    verify_baseline(config, BASELINE)
    normalization = base.read_json(Path(config['m2_output_dir']) / 'results_analysis/eval.json')
    require(normalization['complete'] and all(np.asarray(normalization['normalization'][k]).shape == (5,)
            and np.all(np.asarray(normalization['normalization'][k]) > 0) for k in ('w_ref_m', 'M_ref_Nm')),
            'D2 frozen normalization is incomplete.')
    return dict(status='PASS', solver_enabled=False, d302_geometries=2, d302_new_gaf_shards=168,
                d4_shapes=30, training=26, blind=4, d4_new_gaf_decks=87, d4_conditions=150)


def validate_fit_contract(config):
    rfa = config['rfa']
    require(rfa['rms_tolerance'] <= .01 and rfa['point_tolerance'] <= .05 and rfa['pk_minimum_mac'] >= .99
            and rfa['pk_growth_relative_tolerance'] <= .05 and rfa['pk_frequency_relative_tolerance'] <= .01,
            'Frozen RFA / native PK thresholds may not be relaxed.')


def task(directory, deck, required):
    guard(directory)
    return dict(relative_case=Path(directory).relative_to(V2_OUTPUT).as_posix(), deck=deck, required=required)


def task_complete(item):
    directory = guard(V2_OUTPUT / item['relative_case'])
    if directory.name.startswith('pk_sub'):
        return base.pk_complete(directory, directory.with_name(directory.name.replace('pk_', 'gaf_', 1)))
    if directory.parent.name.endswith('_shards'):
        return base.gaf_complete(directory, shard=True, require_state=True)
    if directory.name.startswith('gaf_sub'):
        return base.gaf_complete(directory)
    return base.native_complete(directory, item['deck'])


def scaled_loads(model, target_mass, source_mass):
    require(target_mass > 0 and source_mass > 0, 'Mass ratio must be positive.')
    require(set(model.loads) == set(range(101, 106)), 'A scaled template must contain all five load SIDs.')
    for cards in model.loads.values():
        for card in cards:
            require(card.type == 'FORCE', 'Only native FORCE templates may be scaled.')
            card.mag *= target_mass / source_mass
    return model


def five_mach_loads(model, cache, references, hardware, config):
    from Nastran import ch4_aero_static
    from Nastran.ch5_rt_ase.m6_symmetric_pipeline import _mirror_node_lookup, _symmetrize_nodal_forces
    from Nastran.pynastran_adapter import new_bulk_model
    loads = new_bulk_model()
    for name, value in (('INREL', -2), ('COUPMASS', 1), ('GRDPNT', 0), ('POST', -1), ('AUTOSPC', 'YES')):
        loads.add_param(name, [value])
    mirror = _mirror_node_lookup(model)
    audits = []
    for k, c in enumerate(config['conditions']):
        ref = next(r for r in references if r['mach'] == c['mach'])
        forces = ch4_aero_static.build_maneuver_nodal_forces(model, cache, mach=c['mach'], q_pa=c['q_nom_Pa'],
            n_z_trim=c['n_z'], total_mass_kg=hardware['total_mass_kg'], alpha_trim_rad=np.deg2rad(ref['trim_alpha_deg']),
            de_trim_rad=np.deg2rad(ref['trim_deg'][0]), cl_caero_flex_per_rad=ref['CL_alpha'],
            cl_de_caero_flex_per_rad=ref['CL_de'], sref=ref['sref_m2'])
        forces, audit = _symmetrize_nodal_forces(forces, model, mirror)
        audits.append(audit)
        for nid, force in sorted(forces.items()): loads.add_force(101 + k, nid, 1., np.asarray(force).tolist())
    require(set(loads.loads) == set(range(101, 106)), 'Generated PM loads must cover all five Mach conditions.')
    return loads, audits


def local_reference(config, stage, row, case):
    target = case / 'results_analysis/rigid_reference.json'
    if target.is_file(): return
    source = case / 'results_analysis/reference_input.json'
    write_json(source, dict(schema='ch5_v2_eval_input_v1', stage=stage,
        cases=[dict(row, mach=m, modal_path=str(case / 'results_analysis/modal_basis.mat')) for m in MACHS]))
    q = lambda x: str(x).replace("'", "''")
    expression = (f"addpath('{q(ROOT / 'matlab')}'); setup_aeroctrlstruc(); "
        f"run_ch5_rt_v2_d4_eval('{q(config['_config_path'])}','{q(source)}','{q(target)}',ReferenceOnly=true);")
    with (case / 'results_analysis/reference_matlab.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(['D:/Program Files/MATLAB/R2026b/bin/matlab.exe', '-batch', expression], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0 and target.is_file(), 'Offline rigid trim failed; inspect reference_matlab.log.')


def prepare_structure(config, stage, row):
    from Nastran.ch4_structure import build_symmetric_ch4_structure
    from Nastran.ch5_rt_ase.d3_hardware import structural_decks
    from Nastran.pynastran_adapter import read_bdf_no_xref, render_bulk_data_lines
    case = guard(row['case_dir']); case.mkdir(parents=True, exist_ok=True)
    metadata = case / 'hardware_mass_properties.json'
    if metadata.is_file():
        truth = base.read_json(metadata)
        require(truth['x_s'] == XS and truth['x_w_m'] == 7.5395, 'Cached hardware differs from D3_02.')
    elif row.get('reuse_modal_dir'):
        src = Path(row['reuse_modal_dir'])
        verify_baseline(config, src)
        truth = base.read_json(src / 'hardware_mass_properties.json')
        shutil.copy2(src / 'structure.bdf', case / 'structure.bdf')
        for leaf in ('sol103', 'sol101', 'results_analysis'):
            (case / leaf).mkdir(exist_ok=True)
            names = {'modal_basis.mat', 'modal_baseline_summary.json', 'native_modal_stress.mat', 'native_static_checks.json'}
            for path in (src / leaf).iterdir():
                if path.is_file() and (path.name in names or (leaf != 'results_analysis' and path.suffix.lower() in ('.bdf', '.json', '.op2', '.f06', '.log'))):
                    shutil.copy2(path, guard(case / leaf / path.name))
    else:
        with tempfile.TemporaryDirectory(dir=case) as temp:
            result = build_symmetric_ch4_structure(row['source_raw'], XS, 7.5395, case / 'structure.bdf',
                symmetric_raw_bdf_cache=Path(temp) / 'raw.bdf', mass_ns_kg=4000.)
        truth = dict(result['mass_properties'], x_s=XS, x_w_m=7.5395, mount_info=result['mount'],
                     candidate_id='D3_02', structure='S0_v2')
        require(truth['bare_mass_kg'] <= config['hardware']['mass_struct_max_kg'] and
                result['mount']['support_mirror_closed'] and np.allclose(result['mount']['support_frames_x_m'], [7.5395], atol=1e-4, rtol=0),
                'Native bare mass / mirror-closed frame gate failed.')
        row['hardware'] = truth
        if row.get('generate_five_loads'):
            local_reference(config, stage, row, case)
            model = read_bdf_no_xref(case / 'structure.bdf', punch=True)
            cache = dict(np.load(Path(row['source_aero']) / 'aero_geometry_cache.npz', allow_pickle=True))
            loads, audits = five_mach_loads(model, cache, base.read_json(case / 'results_analysis/rigid_reference.json')['rows'], truth, config)
            write_json(case / 'results_analysis/load_symmetry.json', dict(status='PASS', conditions=audits))
        else:
            loads = scaled_loads(read_bdf_no_xref(row['source_loads'], punch=True), truth['total_mass_kg'], row['source_mass_kg'])
        structural_decks(case, result['uses_nsm_19103'], ''.join(render_bulk_data_lines(loads, size=16, is_double=True)))
    write_json(metadata, truth)
    row['hardware'] = truth
    return case


def prepare_mesh(config, case, row):
    # Standard DOE skins and aero caches have different upstream parent directories.
    with tempfile.TemporaryDirectory(dir=case) as temp:
        source = Path(temp)
        shutil.copy2(row['source_structure'], source / 'structure.bdf')
        (source / 'aero_sub3').mkdir()
        for name in ('aero.bdf', 'aero_geometry_cache.npz'):
            shutil.copy2(Path(row['source_aero']) / name, source / 'aero_sub3' / name)
        for subdivision in sorted({3, row['subdivision']}):
            base.prepare_aero(config, case, source, subdivision)


def pure_parity_ok(counts):
    return counts.get('MIXED') == 0 and counts.get('S', 0) + counts.get('A', 0) == 12


def modal_cached(stage, case, hardware):
    if base.recovery_cached(case, hardware): return True
    if stage != 'd4': return False
    from scipy.io import loadmat
    summary_path = case / 'results_analysis/modal_baseline_summary.json'
    basis_path = case / 'results_analysis/modal_basis.mat'
    try:
        newest = max((case / 'structure.bdf').stat().st_mtime_ns, (case / 'sol103/main_sol103.op2').stat().st_mtime_ns)
        if min(summary_path.stat().st_mtime_ns, basis_path.stat().st_mtime_ns) < newest: return False
        summary = base.read_json(summary_path)
        if summary['readiness'] != 'PASS' or not pure_parity_ok(summary['selected_counts']) or summary['wrbm']['status'] != 'PASS':
            return False
        basis = loadmat(basis_path, variable_names=['native_basis_valid', 'wrbm_native_valid', 'total_mass_kg', 'cg_basic_m', 'I_frd_kg_m2'])
        return (bool(basis['native_basis_valid'].item()) and bool(basis['wrbm_native_valid'].item())
                and np.allclose(basis['total_mass_kg'].item(), hardware['total_mass_kg'], rtol=1e-10)
                and np.allclose(basis['cg_basic_m'].ravel(), hardware['cg_total_basic_m'], rtol=1e-10, atol=1e-10)
                and np.allclose(basis['I_frd_kg_m2'], hardware['I_total_frd_kg_m2'], rtol=1e-10, atol=1e-8))
    except (OSError, ValueError, KeyError):
        return False


def recover_modal_stage(config, stage, case, truth):
    if stage != 'd4': return base.recover_modal(config, case, case, truth)
    from scipy.io import loadmat, savemat
    from Nastran.ch5_rt_ase.modal_basis import run
    reference = dict(native_mass_kg=truth['total_mass_kg'], native_cg_basic_m=truth['cg_total_basic_m'],
                     native_I_frd_kg_m2=truth['I_total_frd_kg_m2'])
    out = case / 'results_analysis'
    adapter = out / 'modal_mass_reference.json'
    write_json(adapter, dict(strategies=dict(v2=dict(per_mach=[reference]))))
    summary = run(dict(config, source_case=str(case), output_dir=str(out), handoff=str(adapter),
                       handoff_strategy='v2', handoff_condition_index=0))
    require(pure_parity_ok(summary['selected_counts']), 'Require 12 pure S/A modes with 0 MIXED.')
    require(summary['readiness'] == 'PASS', 'Native modal/WRBM recovery failed.')
    packet = {k: v for k, v in loadmat(out / 'modal_basis.mat').items() if not k.startswith('__')}
    packet.update(total_mass_kg=truth['total_mass_kg'], I_frd_kg_m2=truth['I_total_frd_kg_m2'])
    savemat(out / 'modal_basis.mat', packet, do_compression=True)
    return summary


def prepare(config, stage):
    from Nastran.ch5_rt_ase.d3_hardware import prepare_gaf
    from Nastran.ch5_rt_ase.sharded_gaf import prepare_shards
    root = stage_root(stage); rows = plan(config, stage); tasks = []
    cfg0 = dict(config, rfa=dict(config['rfa'], lag_counts=LAGS))
    with output_scope(config):
        for row in rows:
            if row.get('reuse_case_dir'):
                case = Path(row['reuse_case_dir'])
                verify_baseline(config, case)
                row['hardware'] = base.read_json(case / 'hardware_mass_properties.json')
                continue
            case = prepare_structure(config, stage, row)
            prepare_mesh(config, case, row)
            for leaf, deck in (('sol103', 'main_sol103.bdf'), ('sol101', 'main_sol101.bdf')):
                if not base.native_complete(case / leaf, deck): tasks.append(task(case / leaf, deck, [Path(deck).with_suffix('.op2').name]))
            if not base.native_complete(case / 'sol103', 'main_sol103.bdf'): continue
            if not modal_cached(stage, case, row['hardware']): recover_modal_stage(config, stage, case, row['hardware'])
            cfg = base.case_config(cfg0, root, row)
            for mach in MACHS[:3]:
                level = row['subdivision']; prepare_gaf(cfg, case, mach, level)
                directory = case / f'gaf_sub{level}_Ma{base.mach_tag(mach)}'
                if level <= 4:
                    if not base.gaf_complete(directory): tasks.append(task(directory, 'main_sol145.bdf', base.gaf_outputs()))
                else:
                    for shard in prepare_shards(cfg, row['case_id'], mach, level):
                        directory = root / shard['relative_case'].split('/', 1)[1]
                        if not base.gaf_complete(directory, shard=True, require_state=True):
                            tasks.append(task(directory, 'main_sol145.bdf', base.gaf_outputs(shard=True)))
    prior = root / 'results_analysis/manifest.json'
    if prior.is_file():
        for previous in base.read_json(prior)['tasks']:
            if Path(previous['relative_case']).name.startswith('pk_sub') and not task_complete(previous): tasks.append(previous)
    manifest = dict(schema='ch5_v2_manifest_v1', stage=stage, cases=rows, tasks=tasks, wave=base.task_wave(tasks))
    write_json(root / 'results_analysis/manifest.json', manifest)
    description(stage)
    return manifest


def verify_baseline(config, case):
    from Nastran.ch5_rt_ase.m2_fit import audit_rfa_cache_entry
    from scipy.io import loadmat
    require(case.resolve() == BASELINE.resolve(), 'Only the exact D3_02 M00 baseline may be reused.')
    truth = base.read_json(case / 'hardware_mass_properties.json')
    require(truth['x_s'] == XS and truth['x_w_m'] == 7.5395 and base.recovery_cached(case, truth), 'Baseline hardware/modal mismatch.')
    require(base.read_json(case / 'results_analysis/native_static_checks.json')['status'] == 'PASS', 'Baseline static acceptance missing.')
    basis = loadmat(case / 'results_analysis/modal_basis.mat')
    for level in (3, 4):
        require(base.read_json(case / f'aero_sub{level}/aligned_geometry_validation.json')['patch_count'] == 19,
                'Baseline reuse requires the accepted 19-patch geometry.')
    for mach in MACHS:
        directory = case / (('gaf_sub4_Ma' if mach <= 4 else 'piston_Ma') + base.mach_tag(mach))
        require(audit_rfa_cache_entry(directory, config=config, require_training_msp=mach <= 4)['reusable'], 'Baseline RFA cache not accepted.')
        require(base.read_json(directory / ('RFA_native_PK_validation.json' if mach <= 4 else 'piston_PK_validation.json'))['status'] == 'PASS',
                'Baseline PK gate missing.')
        packet = loadmat(directory / 'validated_hybrid_packet.mat')
        ratio = float(packet['E_GPa'].item()) / 70.
        require(np.allclose(packet['frequency_Hz'].ravel(), basis['frequency_Hz'].ravel() * np.sqrt(ratio), rtol=1e-10)
                and np.allclose(packet['wrbm_Nm'], basis['wrbm_Nm'] * ratio, rtol=1e-10),
                'Packet does not belong to the exact D3_02 modal basis.')


def remote_guard(config, run):
    require(run and config['solver_enabled'], 'Remote actions require --run AND solver_enabled=true.')


def worker_limits(nodes, wave, requested=None):
    require(nodes and len(nodes) == len(set(nodes)) and set(nodes) <= {'3389', '6002'}, 'Invalid node selection.')
    requested = requested or {}
    require(set(requested) <= set(nodes), 'A concurrency limit names an unselected node.')
    result = {}
    for node in nodes:
        limit = int(requested.get(node, 32 if node == '3389' else 8))
        cap = 8 if node == '6002' and wave in ('gaf', 'mixed') else 32
        require(1 <= limit <= cap, f'{node} worker limit must be in 1..{cap} for {wave}.')
        result[node] = limit
    return result


def partition_tasks(tasks, nodes, caps):
    """Largest-remainder allocation; ties follow node order, task order is preserved."""
    require(nodes and len(nodes) == len(set(nodes)) and set(nodes) == set(caps), 'Invalid partition nodes/caps.')
    require(all(isinstance(caps[node], int) and caps[node] > 0 for node in nodes), 'Partition caps must be positive integers.')
    total = sum(caps[node] for node in nodes)
    counts = [len(tasks) * caps[node] // total for node in nodes]
    order = sorted(range(len(nodes)), key=lambda i: (-(len(tasks) * caps[nodes[i]] % total), i))
    for i in order[:len(tasks) - sum(counts)]: counts[i] += 1
    result, start = {}, 0
    for node, count in zip(nodes, counts):
        result[node] = tasks[start:start + count]
        start += count
    return result


def run_stage(config, stage, *, run=False, collect=False, nodes=('3389',), limits=None):
    remote_guard(config, run)
    from Nastran.ch5_rt_ase.dual_node_runner import submit_batch, collect_batch
    root = stage_root(stage); manifest = base.read_json(root / 'results_analysis/manifest.json')
    tasks = manifest['tasks']; wave = base.task_wave(tasks)
    require(tasks, 'No pending prepared tasks.')
    for item in tasks:
        directory = guard(V2_OUTPUT / item['relative_case'])
        require(root.resolve() in directory.parents, 'Remote task escaped the selected stage.')
    caps = worker_limits(list(nodes), wave, limits)
    partitions = partition_tasks(tasks, nodes, caps)
    receipts = []
    for node in nodes:
        shard = partitions[node]
        if not shard: continue
        if collect:
            receipts.extend(collect_batch(node, V2_OUTPUT, '', shard, profile='ch5_v2'))
        else:
            receipts.append(submit_batch(node, V2_OUTPUT, '', shard, stage.replace('-', '_') + '_' + wave,
                smp=1, max_workers=caps[node], memory=config['remote']['memory_per_job'],
                timeout_seconds=config['remote']['timeout_seconds'], run=True, solver_enabled=True, profile='ch5_v2'))
    counts = {s: sum(r.get('status', 'NOT_STARTED') == s for r in receipts)
              for s in ('PASS', 'RUNNING', 'QUEUED', 'FAIL', 'TIMEOUT', 'NOT_STARTED')}
    result = dict(status='COLLECTED' if collect else 'SUBMITTED', nodes=list(nodes), wave=wave, receipts=receipts,
                  counts=counts, all_pass=collect and len(receipts) == len(tasks) and counts['PASS'] == len(tasks))
    write_json(root / 'results_analysis/remote_status.json', result)
    return result


def postprocess(config, stage):
    from Nastran.ch5_rt_ase.d3_hardware import static_checks
    from Nastran.ch5_rt_ase.sharded_gaf import assemble_shards
    from Nastran.ch5_rt_ase.m2_fit import fit_case, finalize_case
    from Nastran.ch5_rt_ase.postprocess import native_samples, validate_physical_gaf, prepare_pk_replay
    from Nastran.ch5_rt_ase.native_checks import validate_replay, rfa_native_pk, piston_pk_check
    root = stage_root(stage); manifest = base.read_json(root / 'results_analysis/manifest.json')
    cfg0 = dict(config, rfa=dict(config['rfa'], lag_counts=LAGS))
    statuses, evaluations, pending = [], [], []
    with output_scope(config):
        for row in manifest['cases']:
            reused = bool(row.get('reuse_case_dir'))
            case = Path(row.get('reuse_case_dir') or row['case_dir'])
            if reused:
                verify_baseline(config, case)
            else:
                guard(case)
                if not base.native_complete(case / 'sol103', 'main_sol103.bdf') or not base.native_complete(case / 'sol101', 'main_sol101.bdf'):
                    statuses.append(dict(case_id=row['case_id'], status='PENDING_NATIVE_STRUCTURE')); continue
                if not modal_cached(stage, case, row['hardware']): recover_modal_stage(config, stage, case, row['hardware'])
                static_path = case / 'results_analysis/native_static_checks.json'
                if not base.stress_recovery_cached(case, case / 'sol101/main_sol101.op2', 5) or not static_path.is_file():
                    require(static_checks(config, case)['status'] == 'PASS', 'Native static/stress closure failed.')
                else: require(base.read_json(static_path)['status'] == 'PASS', 'Cached static gate failed.')
                local_reference(config, stage, row, case)
            cfg = base.case_config(cfg0, root, row)
            for mach in MACHS:
                level = row['subdivision']
                directory = case / ((f'gaf_sub{level}_Ma' if mach <= 4 else 'piston_Ma') + base.mach_tag(mach))
                state = dict(case_id=row['case_id'], mach=mach, status='PENDING_GAF'); statuses.append(state)
                if not reused:
                    if mach <= 4:
                        if level >= 6:
                            shards = directory.with_name(directory.name + '_shards')
                            if not all(base.gaf_complete(shards / f'k{i:02d}', shard=True, require_state=True) for i in range(1, 29)): continue
                            states = [base.read_json(shards / f'k{i:02d}/solver_state.json') for i in range(1, 29)]
                            out_state = directory / 'solver_state.json'
                            if not (directory / 'physical_gaf.npz').is_file() or not out_state.is_file() or base.read_json(out_state).get('finished_epoch') != max(s.get('finished_epoch', 0) for s in states):
                                assembled = assemble_shards(cfg, row['case_id'], mach, level)
                                write_json(out_state, {k: v for k, v in assembled.items() if k != 'validation'})
                        else:
                            if not base.gaf_complete(directory): continue
                            validation = directory / 'physical_gaf_validation.json'
                            if not validation.is_file() or validation.stat().st_mtime_ns < (directory / 'main_sol145.op2').stat().st_mtime_ns:
                                native_samples(cfg, row['case_id'], directory)
                                require(validate_physical_gaf(directory)['status'] == 'PASS', 'Physical GAF gate failed.')
                    elif not (directory / 'physical_gaf.npz').is_file():
                        calibration_row = dict(row, shape='M00_ref_S') if stage == 'd4' else row
                        base.calibrated_piston(config, case, calibration_row, mach)
                        write_json(directory / 'calibration_source.json', dict(shape=row['shape'], calibration_shape=calibration_row['shape'], x_ref_basic_m=10.))
                    base.invalidate_geometry_fit(case, directory, level)
                    hold = fit_case(directory, True, cfg, ranks=tuple(LAGS)); state['status'] = hold['status']
                    if hold['status'] != 'HOLDOUT_PASS_PENDING_FINAL_BLIND': continue
                    final = finalize_case(cfg, directory); state['status'] = final['status']
                    if final['status'] != 'PASS': continue
                    if mach <= 4:
                        replay = case / f'pk_sub{level}_Ma{base.mach_tag(mach)}'
                        if not base.pk_complete(replay, directory):
                            prepare_pk_replay(cfg, row['case_id'], mach, level)
                            pending.append(task(replay, 'main_sol145.bdf', ['main_sol145.op2']))
                            state['status'] = 'PENDING_NATIVE_PK'; continue
                        require(validate_replay(cfg, replay)['status'] == 'PASS', 'Native PK replay failed.')
                        state['status'] = rfa_native_pk(cfg, directory, level)['status']
                    else: state['status'] = piston_pk_check(cfg, directory)['status']
                else: state['status'] = 'PASS'
                if state['status'] == 'PASS':
                    evaluations.append(dict(row, mach=mach, case_dir=str(case), packet_path=str(directory / 'validated_hybrid_packet.mat'),
                        modal_path=str(case / 'results_analysis/modal_basis.mat'), stress_path=str(case / 'results_analysis/native_modal_stress.mat'),
                        static_path=str(case / 'results_analysis/native_static_checks.json')))
    retained = [item for item in manifest['tasks'] if not task_complete(item)]
    all_tasks = {item['relative_case']: item for item in retained + pending}
    manifest['tasks'] = list(all_tasks.values()); manifest['wave'] = base.task_wave(manifest['tasks'])
    write_json(root / 'results_analysis/manifest.json', manifest)
    expected = 10 if stage == 'd302-precheck' else 150
    ready = len(evaluations) == expected
    mesh_failed = False
    if ready and stage == 'd302-precheck':
        mesh_failed = precheck_mesh(config, manifest['cases'])['status'] != 'PASS'
        ready = not mesh_failed
    write_json(root / 'results_analysis/evaluator_input.json', dict(schema='ch5_v2_eval_input_v1', stage=stage,
        cases=evaluations if ready else [], status='READY_MATLAB' if ready else 'PENDING_OR_FAILED_NATIVE'))
    result = dict(status='READY_MATLAB' if ready else 'MESH_FAILED' if mesh_failed else 'PENDING_OR_FAILED_NATIVE', accepted=len(evaluations), expected=expected, cases=statuses)
    write_json(root / 'results_analysis/analysis_summary.json', result)
    description(stage)
    return result


def precheck_mesh(config, cases):
    official_path = Path(config['m2_output_dir']) / 'M00_ref_S/results_analysis/mesh_sub6_vs_sub7_summary.json'
    official = base.read_json(official_path)
    row = next(r for r in cases if r['shape'] == 'M00_ref_S')
    fine = guard(row['case_dir'])
    diagnostics = []
    for mach in MACHS:
        leaf = ('gaf_sub{}_Ma' if mach <= 4 else 'piston_Ma')
        coarse_data = dict(np.load(BASELINE / (leaf.format(4) + base.mach_tag(mach)) / 'physical_gaf.npz'))
        fine_data = dict(np.load(fine / (leaf.format(7) + base.mach_tag(mach)) / 'physical_gaf.npz'))
        # M00 modal matrices were copied from this exact hardware, so the transform is identity.
        diagnostics.append(dict(mach=mach, **base.mesh_errors(coarse_data, fine_data, np.eye(12))))
    result = dict(status='PASS' if official['status'] == 'PASS' else 'FAIL',
        official_mesh_gate=dict(source=str(official_path), status=official['status']),
        screening_fidelity_audit=dict(role='COARSE_SCREENING_DIAGNOSTIC', levels=[4, 7], cases=diagnostics))
    write_json(PRECHECK / 'results_analysis/mesh_validation.json', result)
    return result


def sync_inventory(config, stage):
    manifest = stage_root(stage) / 'results_analysis/evaluator_input.json'
    data = base.read_json(manifest)
    require(data.get('status') == 'READY_MATLAB' and len(data['cases']) == (150 if stage == 'd4' else 10), 'Only fully accepted manifests may be synchronized.')
    paths = [*(p for p in ROOT.joinpath('matlab').rglob('*') if p.is_file() and p.suffix.lower() not in
               ('.op2', '.pyc', '.log', '.asv')), Path(config['_config_path']), *TRUTHS,
             Path(config['m2_output_dir']) / 'results_analysis/eval.json', manifest]
    for item in data['cases']:
        paths.extend(Path(item[k]) for k in ('packet_path', 'modal_path', 'stress_path', 'static_path'))
    unique = sorted(set(p.resolve() for p in paths))
    require(all(p.is_file() and p.suffix.lower() != '.op2' and ROOT in p.parents for p in unique), 'MATLAB sync permits repository files only, never OP2.')
    return [dict(local=str(p), relative=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size,
                 sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in unique]


def matlab_expression(stage, indices=None, collect=False, config_name='project_config_ch5_rt_ase_v2.json'):
    root = stage_root(stage).relative_to(ROOT).as_posix()
    args = ',CollectOnly=true' if collect else ',CaseIndices=[' + ' '.join(map(str, indices)) + '],SingleThread=true,Resume=true'
    # Empty output still writes stage-local checkpoints in the new evaluator.
    output = root + '/results_analysis/eval.json' if collect else ''
    require("'" not in config_name and '\n' not in config_name, 'Invalid remote configuration path.')
    return ("addpath('matlab'); setup_aeroctrlstruc(); run_ch5_rt_v2_d4_eval('" + config_name + "','"
            + root + "/results_analysis/evaluator_input.json','" + output + "'" + args + ');')


def matlab_remote(config, stage, *, run=False, status=False, collect=False, workers=12):
    remote_guard(config, run)
    require(1 <= workers <= 16 and not (status and collect), 'MATLAB workers must be 1..16; status and collect are exclusive.')
    from Nastran.rt_common.cluster import ClusterNodeClient, get_node_spec
    root = stage_root(stage); relative = root.relative_to(ROOT).as_posix() + '/results_analysis'
    config_name = Path(config['_config_path']).resolve().relative_to(ROOT).as_posix()
    with ClusterNodeClient(get_node_spec('6002', profile='ch5_v2'), remote_root=WORKSPACE, local_output_guard=guard) as client:
        if status:
            expression = f"find {shlex.quote(WORKSPACE + '/' + relative)} -maxdepth 1 -name 'eval_case_*.mat' | wc -l"
            return dict(completed=int(client.command(expression).strip()), expected=150 if stage == 'd4' else 10)
        if collect:
            command = 'cd ' + shlex.quote(WORKSPACE) + ' && /opt/matlab/MATLAB/R2026b/bin/matlab -batch ' + shlex.quote(matlab_expression(stage, collect=True, config_name=config_name))
            client.command(command, timeout=7200)
            client.download(relative + '/eval.json', root / 'results_analysis/eval.json')
            return dict(status='COLLECTED', complete=base.read_json(root / 'results_analysis/eval.json')['complete'])
        inventory = sync_inventory(config, stage)
        pid_glob = shlex.quote(WORKSPACE + '/' + relative) + '/matlab_worker_*.pid'
        client.command('for p in ' + pid_glob + '; do if test -f "$p" && kill -0 "$(cat "$p")" 2>/dev/null; then exit 1; fi; done')
        for item in inventory:
            target = client.remote_path(item['relative'])
            if client.stat_size(item['relative']) == item['bytes']:
                remote_hash = client.command('sha256sum -- ' + shlex.quote(target)).split()[0]
                if remote_hash == item['sha256']: continue
            client.upload(item['local'], item['relative'])
        count = 150 if stage == 'd4' else 10
        receipts = []
        for worker in range(min(workers, count)):
            indices = list(range(worker + 1, count + 1, workers))
            expr = matlab_expression(stage, indices, config_name=config_name)
            pref = WORKSPACE + '/' + relative + f'/matlab_pref_{worker + 1:02d}'
            log = WORKSPACE + '/' + relative + f'/matlab_worker_{worker + 1:02d}.log'
            pid = WORKSPACE + '/' + relative + f'/matlab_worker_{worker + 1:02d}.pid'
            script = ('cd ' + shlex.quote(WORKSPACE) + '; mkdir -p ' + shlex.quote(pref) + '; '
                      + 'export MATLAB_PREFDIR=' + shlex.quote(pref) + '; exec /opt/matlab/MATLAB/R2026b/bin/matlab -batch ' + shlex.quote(expr))
            command = ('if test -f ' + shlex.quote(pid) + ' && kill -0 "$(cat ' + shlex.quote(pid) + ')" 2>/dev/null; then exit 1; fi; '
                       + 'nohup bash -c ' + shlex.quote(script) + ' >' + shlex.quote(log) + ' 2>&1 < /dev/null & echo $! >' + shlex.quote(pid))
            client.command(command)
            receipts.append(dict(worker=worker + 1, case_indices=indices))
    result = dict(status='SUBMITTED', workers=receipts)
    write_json(root / 'results_analysis/matlab_remote_status.json', result)
    return result


def d302_report(config):
    own = base.read_json(PRECHECK / 'results_analysis/eval.json')
    prior = base.read_json(V2_OUTPUT / 'm3_hardware_screening/stage_b/results_analysis/eval.json')
    require(own['complete'] and prior['complete'], 'Both dual-geometry evaluations must be complete.')
    rows = own['rows'] + [r for r in prior['rows'] if r['candidate_id'] in ('D3_08', 'D3_12') and r['controller'] in ('C4', 'C4p', 'C5a')]
    nominal = [r for r in own['rows'] if r['controller'] == 'C5a' and r['thermal_profile'] == 'T177_2024T3' and r['zeta_s'] == 0 and r['command_shape'] == 'pulse']
    appendix = [r for r in own['rows'] if r['controller'] == 'C5a' and r['thermal_profile'] == 'T177_2024T3' and r['zeta_s'] == 0 and r['command_shape'] == 'step']
    m00 = {r['mach'] for r in nominal if r['shape'] == 'M00_ref_S' and r['mach'] in MACHS and r['pass'] and r['stable']}
    pf = {r['mach'] for r in nominal if r['shape'] == 'PF_S_star' and r['mach'] in MACHS and r['pass'] and r['stable']}
    counts = dict(m00_pulse_feasible=len(m00), pf_pulse_feasible=len(pf),
                  dual_intersection_pulse_feasible=len(m00 & pf),
                  appendix_C5a_feasible=sum(bool(r['pass'] and r['stable']) for r in appendix))
    gate = 'PASS' if len(nominal) == 10 and len(m00 & pf) >= 3 and len(pf) >= 4 else 'WARNING_REVIEW_REQUIRED'
    result = dict(status=gate, comparison=rows, nominal_C5a_feasible=len(m00) + len(pf), **counts,
                  gate_definition='C5a nominal zeta=0 pulse: ten rows, dual-geometry intersection >=3/5 and PF >=4/5; step is appendix only.')
    write_json(PRECHECK / 'results_analysis/D302_comparison.json', result)
    import csv
    keys = ['candidate_id', 'shape', 'mach', 'controller', 'thermal_profile', 'zeta_s', 'command_shape', 'pass', 'J_S_D', 'J_C', 'K_A']
    with guard(PRECHECK / 'results_analysis/D302_comparison.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, keys, extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    description('d302-precheck')
    return dict(status=gate, nominal_C5a_feasible=result['nominal_C5a_feasible'], **counts)


def description(stage):
    root = stage_root(stage); guard(root).mkdir(parents=True, exist_ok=True)
    text = (f'采用任务：第五章 v2 方案 B 里程碑 1，阶段 {stage}，硬件 D3_02；实际状态见 results_analysis/analysis_summary.json。\n'
        '来源：第四章 v2 对称原始结构、构网参考、载荷；D3_02 M00 原生结果只读复用；D2 eval.json 冻结归一化。\n'
        '目录：D3_02_* 为独立几何算例，results_analysis 为阶段汇总；其他既有目录本次未参与。\n'
        '入口：python -B -m Nastran.ch5_rt_ase.ch5_v2_d4_pipeline [command]；省略 command 默认 check，只读。\n'
        '命令：check；d302-prepare/run/postprocess/matlab-remote/report；d4-prepare/run/postprocess/matlab-remote/surrogate/report。\n'
        '顺序：prepare -> run --run -> run --run --collect -> postprocess，按模态/GAF/PK波次重复；READY_MATLAB后MATLAB -> surrogate/report。\n'
        '--config PATH：v2 JSON，默认项目根配置，相对当前目录。--run：显式远端授权且solver_enabled=true。\n'
        '--collect：run仅回收；matlab-remote合并并下载。--status：仅matlab-remote检查点计数，与collect互斥，仍需双重授权。\n'
        '--nodes 3389 6002：run节点，多值空格分隔，默认仅3389。--node-workers NODE=N：可重复，每节点正整数上限；3389默认32，6002默认8，GAF严格不超过8。\n'
        '--workers N：MATLAB进程，默认12，上限16。MA37B_SSH_PASSWORD供既有客户端使用；节点能力来自cluster_nodes.json/ch5_v2。\n'
        'MATLAB入口：run_ch5_rt_v2_d4_eval(configPath,manifestOrPath,outputJson="",Name=Value)，manifest为路径或结构体，异构cases可用cell。\n'
        'CaseIndices=[]全部，或唯一正整数索引；Resume=true复用匹配检查点；SingleThread=true；Appendix=true仅预检step。\n'
        'MergeExistingOutput=false；设true且CaseIndices非空、outputJson已存在时，仅替换指定(case_id,mach)，保留其余记录并按manifest排序；缺失或重复记录拒绝写回。\n'
        'flight_quality_overrides.ma12：roll_t90_max_s为标量秒（v2配置5.0，省略4.5）；roll_beta_peak_max_deg为标量度（v2配置1.5，省略1.2），只作用于Ma12滚转两项门限。\n'
        'ContractOnly=false只查协议；ReferenceOnly=false仅离线配平且不要求模态；CollectOnly=false只合并检查点；Evaluator/ReferenceBuilder为离线测试句柄。\n'
        '固定口径：D4 sub4单deck，预检sub7分片，19-patch；MS-RFA阶次12/16/20/24/28/32/36，RMS<=1%、点误差<=5%、MAC>=.99、training_msp_pass。\n'
        'D4 C1内部采用C1_opt逐外形刚体整定，与C3/C5a同为64候选名义pulse预算；热层与阻尼敏感性重放冻结权重。\n'
        '常用组合（以下远端命令均须另有运行授权和开启求解配置）：\n'
        'python -B -m Nastran.ch5_rt_ase.ch5_v2_d4_pipeline d302-run --run --nodes 3389 --node-workers 3389=24\n'
        'python -B -m Nastran.ch5_rt_ase.ch5_v2_d4_pipeline d4-run --run --nodes 3389 6002 --node-workers 3389=32 --node-workers 6002=8\n'
        '任务按节点并发权重确定性分配；回收保持相同节点、顺序和--node-workers并追加--collect；缺失或失败任务重新prepare后再提交，已完成原生资产跳过。\n'
        'python -B -m Nastran.ch5_rt_ase.ch5_v2_d4_pipeline d4-matlab-remote --run --workers 12\n'
        '上述MATLAB命令追加 --status 查进度，追加 --collect 校验并合并全部检查点；Resume=false仅供明确重算，CollectOnly应保持Resume=true。\n'
        '26训练LOOCV锁定后4双盲一次解封；41^3网格限训练凸包；D5仅输出候选计划。CLI错误退出码2，正常0；数值验收读取JSON状态。\n')
    text += ('d4-surrogate --retrain-after-protocol-update：可选布尔开关，默认false，仅适用d4-surrogate；'
             '门限协议更新并完成物理重评后，显式允许训练签名变化时重做26训练LOOCV锁型及一次双盲评估，覆盖原锁型与验证产物；'
             '相同训练签名下改动双盲标签仍拒绝。省略开关严格复用既有锁型并拒绝签名变化。\n')
    (root / '任务说明.txt').write_text(text, encoding='utf-8')
    if (root / 'results_analysis').is_dir(): catalog(root / 'results_analysis')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = ['check'] + ['d302-' + s for s in ('prepare', 'run', 'postprocess', 'matlab-remote', 'report')] + ['d4-' + s for s in ('prepare', 'run', 'postprocess', 'matlab-remote', 'surrogate', 'report')]
    parser.add_argument('command', choices=commands, nargs='?', default='check')
    parser.add_argument('--config', type=Path, default=V2_CONFIG, help='v2 JSON; default project_config_ch5_rt_ase_v2.json')
    parser.add_argument('--run', action='store_true', help='Remote authorization; solver_enabled must also be true')
    parser.add_argument('--collect', action='store_true', help='Only run/matlab-remote: collect without implicit postprocess')
    parser.add_argument('--status', action='store_true', help='Only matlab-remote: count checkpoints')
    parser.add_argument('--nodes', choices=('3389', '6002'), nargs='+', default=['3389'], help='Nastran nodes; default 3389')
    parser.add_argument('--node-workers', action='append', default=[], metavar='NODE=N', help='Repeatable independent limits; 3389=32, 6002=8')
    parser.add_argument('--workers', type=int, default=12, help='MATLAB processes, 1..16, default 12')
    parser.add_argument('--retrain-after-protocol-update', action='store_true',
                        help='Only d4-surrogate: explicitly relock training LOOCV and unseal blind data after a protocol update')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        base.validate_config(config)
        validate_fit_contract(config)
        command = args.command
        stage = 'd302-precheck' if command.startswith('d302-') else 'd4'
        action = command.split('-', 1)[1] if command != 'check' else 'check'
        require(not args.collect or action in ('run', 'matlab-remote'), '--collect is only valid for remote actions.')
        require(not args.status or action == 'matlab-remote', '--status is only valid for matlab-remote.')
        require(not args.retrain_after_protocol_update or command == 'd4-surrogate',
                '--retrain-after-protocol-update is only valid for d4-surrogate.')
        if action == 'check': result = check(config)
        elif action == 'prepare': result = prepare(config, stage)
        elif action == 'postprocess': result = postprocess(config, stage)
        elif action == 'run':
            limits = dict(x.split('=', 1) for x in args.node_workers)
            result = run_stage(config, stage, run=args.run, collect=args.collect, nodes=args.nodes, limits=limits)
        elif action == 'matlab-remote': result = matlab_remote(config, stage, run=args.run, collect=args.collect, status=args.status, workers=args.workers)
        elif action == 'report' and stage == 'd302-precheck': result = d302_report(config)
        else:
            from Nastran.ch5_rt_ase.ch5_v2_d4_surrogate import run_surrogate, render_report
            result = run_surrogate(config, allow_retrain=args.retrain_after_protocol_update) if action == 'surrogate' else render_report(config)
        print(json.dumps(result, ensure_ascii=False, default=str))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps(dict(status='ERROR', message=str(exc)), ensure_ascii=False)); return 2


if __name__ == '__main__':
    raise SystemExit(main())
