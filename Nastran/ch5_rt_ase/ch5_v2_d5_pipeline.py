"""Chapter 5 v2 D5 native back-substitution, isolated from the running D1--D4 jobs.

Use ``python -B -m Nastran.ch5_rt_ase.ch5_v2_d5_pipeline --help``.
check is read-only. External tools and every SSH action require BOTH --run and
solver_enabled=true. Preparation/recovery write only m5_native_backsub. D6 has
its own guard. Generated MATLAB adapters/config copies live under D5, never in
the shared matlab tree. No existing source/configuration is patched on disk.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import copy
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import types

import numpy as np

from Nastran.ch5_rt_ase import ch5_v2_pipeline as base
from Nastran.ch5_rt_ase import ch5_v2_d4_pipeline as d4
from Nastran.ch5_rt_ase import config as cfg_module
from Nastran.ch5_rt_ase.config import ROOT, V2_OUTPUT, V2_CONFIG, load_config, require

D5 = V2_OUTPUT / 'm5_native_backsub'
REMOTE_FLUENT = '/home/panx/Documents/MA37B_RT_Ch5_v2_D5_Fluent_60cases'
MATLAB = Path(r'D:\Program Files\MATLAB\R2026b\bin\matlab.exe')
MACHS = (.6, 1.4, 4., 8., 12.)
MORPH_KEYS = ('m_wing_SF_deg', 'm_wing_TW_deg', 'm_wing_HL')
LAGS = (12, 16, 20, 24, 28, 32, 36)
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
HARDWARE = {'D3_02': ('S0_v2', tuple(d4.XS), 7.5395),
            'D3_12': ('S_base_xs0', (1., 1., 1., 1.), 8.4574)}
STATES = ('REF', 'ALPHA_p5', 'BETA_p5', 'DE_p15', 'DA_p10', 'DR_p15')


def guard(path):
    path, root = Path(path).resolve(), D5.resolve()
    require(root.name == 'm5_native_backsub' and root.parent == V2_OUTPUT.resolve(), 'D5 root was redirected outside its named scope.')
    require(path == root or root in path.parents, 'D5 write escapes m5_native_backsub.')
    return path


def remote_root(value=REMOTE_FLUENT):
    require(str(value) == REMOTE_FLUENT and '..' not in PurePosixPath(str(value)).parts,
            'Only the isolated D5 Fluent remote root is permitted; Ch4 remote roots are forbidden.')
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)): return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)): return value.item()
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, Path): return str(value)
    return value


def write_json(path, value):
    path = guard(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = guard(path.with_name(path.name + '.tmp'))
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)
    return path


def write_text(path, value):
    path = guard(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8')
    return path


def action_guard(config, run):
    require(run and config.get('solver_enabled') is True,
            'External solver / remote actions require --run AND solver_enabled=true.')


@contextlib.contextmanager
def native_scope():
    token = cfg_module._WRITE_ROOT.set(D5.resolve())
    old = {k: os.environ.get(k) for k in THREAD_VARS}
    try:
        os.environ.update({k: '1' for k in THREAD_VARS})
        yield
    finally:
        cfg_module._WRITE_ROOT.reset(token)
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


def candidates(config=None, payload=None):
    payload = payload if payload is not None else read_json(V2_OUTPUT / 'm4_morph_coopt/results_analysis/d5_backsub_plan.json')
    expected = ['PF_D_star', *('PM_D_star_Ma' + base.mach_tag(m) for m in MACHS), 'BND_01']
    rows = payload['candidates']
    require(len(rows) == 7 and {r['id'] for r in rows} == set(expected), 'Require six adopted shapes and BND_01.')
    result = []
    for name in expected:
        row = copy.deepcopy(next(r for r in rows if r['id'] == name))
        x = np.asarray(row['x_m'], float)
        require(x.shape == (3,) and np.isfinite(x).all() and
                np.all(x >= [-40., -15., 0.]) and np.all(x <= [40., 15., 2500.]), 'Invalid continuous x_m.')
        machs = list(MACHS) if name == 'PF_D_star' else [float(row['critical_mach'] if name == 'BND_01' else row['mach'])]
        require(all(m in MACHS for m in machs), 'Unknown candidate Mach.')
        if name.startswith('PM_'): require(name == 'PM_D_star_Ma' + base.mach_tag(machs[0]), 'PM name/Mach mismatch.')
        row.update(shape=name, x_m=x.tolist(), machs=machs)
        result.append(row)
    return result


def plan(config=None, payload=None):
    result = []
    for hardware, (structure, xs, station) in HARDWARE.items():
        for shape in candidates(config, payload):
            if hardware == 'D3_12' and shape['id'] == 'BND_01': continue
            case_id = hardware + '_' + shape['id']
            result.append(dict(shape, candidate_id=hardware, structure=structure, x_s=list(xs), x_w_m=station,
                case_id=case_id, subdivision=7, split='native_validation',
                case_dir=str(guard(D5 / 'nastran_sub7' / case_id)),
                geometry_dir=str(guard(D5 / 'sculptor_struct' / shape['id']))))
    require(len(result) == 13 and sum(len(r['machs']) for r in result) == 21, 'D5 matrix must be 13 cases / 21 conditions.')
    return result


def fluent_plan(config=None, payload=None):
    result = []
    for gid, row in enumerate(candidates(config, payload)[:6], 1):
        for mach in row['machs']:
            for state in STATES:
                result.append(dict(geometry_id=gid, config_name=row['shape'], mach=mach, state=state,
                    case_id=f'MA37B_Fluent_{gid}_Ma{format(mach,"g").replace(".","p")}_{state}',
                    node='3389' if gid <= 4 else '6002', remote_root=remote_root(),
                    output_dir=str(guard(D5 / 'fluent_60cases'))))
    require(len(result) == 60 and len({r['case_id'] for r in result}) == 60, 'Require 60 distinct Fluent cases.')
    return result


def check(config, payload=None):
    d4.validate_fit_contract(config)
    rows, fluent = plan(config, payload), fluent_plan(config, payload)
    return dict(status='PASS', solver_enabled=config['solver_enabled'], structures=len(rows), conditions=21,
        continuous_shapes=7, adopted_pairs=10, fluent_cases=60, fluent_meshes=24,
        fluent_node_cases={n: sum(r['node'] == n for r in fluent) for n in ('3389', '6002')},
        write_root=str(D5), remote_root=remote_root(), lag_counts=LAGS)


def bound_module(module, updates):
    """Rebind functions into a private namespace; the imported module stays unchanged."""
    out = types.ModuleType(module.__name__ + '_d5_bound'); out.__dict__.update(vars(module)); out.__dict__.update(updates)
    for name, value in vars(module).items():
        if inspect.isfunction(value) and value.__module__ == module.__name__:
            raw = inspect.unwrap(value)
            fn = types.FunctionType(raw.__code__, out.__dict__, raw.__name__, raw.__defaults__, raw.__closure__)
            fn.__kwdefaults__ = raw.__kwdefaults__
            out.__dict__[name] = contextlib.contextmanager(fn) if name == 'isolated_v2_pipeline' else fn
    out.__dict__.update(updates)
    return out


def replace_once(source, before, after):
    require(source.count(before) == 1, 'Upstream adapter seam changed: ' + before[:90])
    return source.replace(before, after, 1)


def matlab_adapter(source=None):
    """Generate a D5-only driver from checked seams of the existing physical evaluator."""
    source = source if source is not None else (ROOT / 'matlab/ch5_rt_ase/run_ch5_rt_v2_d4_eval.m').read_text(encoding='utf-8')
    source = source.replace('run_ch5_rt_v2_d4_eval', 'run_ch5_rt_v2_d5_eval')
    source = replace_once(source, "repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));", "repo=string(config_root(configPath));")
    source = replace_once(source, '["d4","d302-precheck"]', '["d5-native","d5-surrogate"]')
    start = source.index("root=fullfile(repo,'output/MA37B_RT_Ch5_ASE_v2/m4_morph_coopt');")
    end = source.index('if strlength(outputJson)>0', start)
    source = source[:start] + "root=string(config.d5_root);\n" + source[end:]
    source = replace_once(source, 'controllers=["C1","C3","C5a"];\nif stage=="d302-precheck", controllers=["C4","C4p","C5a"]; end',
        'controllers=["C1","C3","C5a"];\nif stage=="d5-native", controllers=["C1","C3","C4","C4p","C5a"]; end')
    source = source.replace('appendix=options.Appendix && stage=="d302-precheck";', 'appendix=options.Appendix && stage=="d5-native";')
    source = source.replace('rigid = config.evaluation_stage=="d4" && label=="C1";', 'rigid = label=="C1";')
    before = '''if config.evaluation_stage=="d302-precheck" && string(item.shape)=="PF_S_star"
    data=jsondecode(fileread(fullfile(fileparts(config.piston_calibration),'step9_stage_b_matlab_input.json')));
    native=data.cases; source="native_fluent"; name="PF_S_star";
end'''
    source = replace_once(source, before, '''if config.evaluation_stage=="d5-native"
    data=jsondecode(fileread(config.d5_native_input));
    native=data.cases; source="native_fluent"; name=string(item.shape);
end''')
    start = source.index('function complete=complete_stage('); end = source.index('function value=resolve_path(', start)
    source = source[:start] + '''function complete=complete_stage(stage,cases)
expected=11; if stage=="d5-native", expected=20; end
keys=string({cases.case_id})+"@"+string([cases.mach]);
complete=numel(keys)==expected && numel(unique(keys))==expected;
end

''' + source[end:]
    source = replace_once(source, "summary.status='EVALUATED';", "summary.status='EVALUATED';\nsummary.aero_source=config.d5_aero_source;")
    source += "\nfunction root=config_root(path)\nc=jsondecode(fileread(path)); root=c.ch4_root;\nend\n"
    return source


def runtime_config(config, *, remote=False):
    result = copy.deepcopy(config)
    if remote:
        ws = d4.WORKSPACE
        result['ch4_root'] = ws
        result['d5_root'] = ws + '/output/MA37B_RT_Ch5_ASE_v2/m5_native_backsub'
        result['d5_native_input'] = result['d5_root'] + '/results_analysis/d5_native_fluent_input.json'
        for k in ('handoff', 'source_case', 'static_surrogate', 'piston_calibration', 'm2_output_dir'):
            if k in result and result[k]:
                p = Path(result[k])
                if p.is_absolute() and ROOT.resolve() in p.resolve().parents:
                    result[k] = p.resolve().relative_to(ROOT.resolve()).as_posix()
        return result
    result['ch4_root'] = str(ROOT); result['d5_root'] = str(D5.resolve())
    result['d5_native_input'] = str(D5 / 'results_analysis/d5_native_fluent_input.json')
    return result


def frozen_normalization(config):
    data = read_json(Path(config['m2_output_dir']) / 'results_analysis/eval.json')
    require(data.get('complete') is True and 'normalization' in data, 'Complete frozen D2 normalization required.')
    for name in ('w_ref_m', 'M_ref_Nm'):
        value = np.asarray(data['normalization'][name], float)
        require(value.shape == (5,) and np.isfinite(value).all() and np.all(value > 0), 'Five positive finite D2 scales required.')
    return data['normalization']


def prepare_adapter(config):
    write_text(D5 / 'results_analysis/matlab/run_ch5_rt_v2_d5_eval.m', matlab_adapter())
    return D5 / 'results_analysis/matlab'


def run_matlab(config, expression, log, *, run=False, executable=MATLAB):
    action_guard(config, run)
    log = guard(log); log.parent.mkdir(parents=True, exist_ok=True)
    pref = guard(log.with_suffix('.pref')); pref.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MATLAB_PREFDIR=str(pref), **{k: '1' for k in THREAD_VARS})
    with log.open('wb') as stream:
        result = subprocess.run([str(executable), '-batch', expression], cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0, f'Local MATLAB failed; inspect {log}')


def mq(value):
    return str(value).replace('\\', '/').replace("'", "''")


def reference(config, row, *, native=False, run=False):
    case = guard(row['case_dir']); name = 'rigid_reference_native.json' if native else 'rigid_reference.json'
    target = case / 'results_analysis' / name
    if target.is_file():
        data = read_json(target)
        require(data.get('hardware') == clean(row['hardware']), 'Rigid reference hardware differs.')
        return data
    action_guard(config, run)
    adapter = prepare_adapter(config)
    use_remote = os.environ.get('CH5_D5_MATLAB_MODE', 'remote').lower() == 'remote'
    c = runtime_config(config, remote=use_remote)
    c['d5_aero_source'] = 'native_fluent' if native else 'surrogate'
    cfg = write_json(case / 'results_analysis/reference_config.json', c)
    source = write_json(case / 'results_analysis/reference_input.json', dict(schema='ch5_v2_eval_input_v1',
        stage='d5-native' if native else 'd5-surrogate', cases=[dict(row, mach=m) for m in (row['machs'] if native else MACHS)]))
    if use_remote:
        from Nastran.rt_common.cluster import ClusterNodeClient, get_node_spec
        ws = d4.WORKSPACE
        rel_adapter = adapter.resolve().relative_to(ROOT.resolve()).as_posix()
        rel_cfg = cfg.resolve().relative_to(ROOT.resolve()).as_posix()
        rel_src = source.resolve().relative_to(ROOT.resolve()).as_posix()
        rel_tgt = target.resolve().relative_to(ROOT.resolve()).as_posix()
        with ClusterNodeClient(get_node_spec('6002', profile='ch5_v2'), remote_root=ws, local_output_guard=guard) as cli:
            to_sync = [adapter / 'run_ch5_rt_v2_d5_eval.m', cfg, source]
            if native:
                to_sync.append(D5 / 'results_analysis/d5_native_fluent_input.json')
            for p in to_sync:
                rel = p.resolve().relative_to(ROOT.resolve()).as_posix()
                cli.upload(p, rel)
            expr = (f"cd('{ws}'); addpath('matlab'); setup_aeroctrlstruc(); addpath('{ws}/{rel_adapter}'); "
                    f"maxNumCompThreads(1); run_ch5_rt_v2_d5_eval('{rel_cfg}','{rel_src}','{rel_tgt}',ReferenceOnly=true);")
            logf = f"{ws}/{rel_tgt}.log"
            cli.command(f"cd {shlex.quote(ws)} && /opt/matlab/MATLAB/R2026b/bin/matlab -batch {shlex.quote(expr)} </dev/null > {shlex.quote(logf)} 2>&1; ec=$?; cat {shlex.quote(logf)}; exit $ec", timeout=300)
            cli.download(rel_tgt, target)
        return read_json(target)
    expression = (f"addpath('{mq(ROOT / 'matlab')}'); setup_aeroctrlstruc(); addpath('{mq(adapter)}'); "
                  f"run_ch5_rt_v2_d5_eval('{mq(cfg)}','{mq(source)}','{mq(target)}',ReferenceOnly=true);")
    run_matlab(config, expression, case / 'results_analysis/reference_matlab.log', run=run)
    return read_json(target)


def prepare_structure(config, row, geometry, *, run=False):
    from Nastran.ch4_structure import build_symmetric_ch4_structure
    from Nastran.ch4_aero_static import build_symmetric_aero_model_for_case
    from Nastran.ch5_rt_ase.d3_hardware import structural_decks
    from Nastran.pynastran_adapter import read_bdf_no_xref, render_bulk_data_lines
    case = guard(row['case_dir']); case.mkdir(parents=True, exist_ok=True)
    target = case / 'hardware_mass_properties.json'
    if target.is_file():
        truth = read_json(target)
        require(truth['x_s'] == row['x_s'] and truth['x_w_m'] == row['x_w_m'], 'Existing D5 hardware changed.')
    else:
        result = build_symmetric_ch4_structure(geometry['structure_bdf'], row['x_s'], row['x_w_m'], case / 'structure.bdf',
            symmetric_raw_bdf_cache=case / 'structure_sym_raw.bdf', mass_ns_kg=4000.)
        require(result['mount']['support_mirror_closed'], 'Mount is not mirror closed.')
        require(np.allclose(result['mount']['support_frames_x_m'], [row['x_w_m']], atol=1e-4, rtol=0), 'Wrong frame mount.')
        truth = dict(result['mass_properties'], x_s=row['x_s'], x_w_m=row['x_w_m'], candidate_id=row['candidate_id'],
                     structure=row['structure'], uses_nsm_19103=result['uses_nsm_19103'])
        require(truth['bare_mass_kg'] <= config['hardware']['mass_struct_max_kg'] + 1e-6, 'Hardware mass budget exceeded.')
        write_json(target, truth)
    row['hardware'] = truth
    if not (case / 'aero_sub3/aero_geometry_cache.npz').is_file():
        h = read_json(config['handoff'])['strategies']['M00_ref_on_S']['per_mach'][0]
        # The frozen reference dimensions, never new geometry-dependent normalization.
        ref = h.get('reference', {})
        build_symmetric_aero_model_for_case(geometry['surface_msh'], case / 'structure.bdf', case / 'aero_sub3',
            sref=float(ref.get('sref_m2', 78.9707)), cref=float(ref.get('cref_m', 15.05)),
            bref=float(ref.get('bref_m', 14.40)), cg_m=truth['cg_total_basic_m'], subdivision=3)
    base.prepare_aero(config, case, case, 7)
    if not (case / 'sol101/sol101_loads.bdf').is_file():
        refs = reference(config, row, run=run)
        model = read_bdf_no_xref(case / 'structure.bdf', punch=True)
        cache = dict(np.load(case / 'aero_sub3/aero_geometry_cache.npz', allow_pickle=False))
        loads, audits = d4.five_mach_loads(model, cache, refs['rows'], truth, config)
        write_json(case / 'results_analysis/load_symmetry.json', dict(status='PASS', conditions=audits))
        structural_decks(case, truth['uses_nsm_19103'], ''.join(render_bulk_data_lines(loads, size=16, is_double=True)))
    return row


def nastran_prepare(config, *, run=False):
    from Nastran.ch4_structure import generate_continuous_morph_geometry_and_structure
    from Nastran.ch5_rt_ase.d3_hardware import prepare_gaf
    from Nastran.ch5_rt_ase.sharded_gaf import prepare_shards
    rows, geometries, tasks = plan(config), {}, []
    with native_scope():
        for row in rows:
            shape = row['shape']
            if shape not in geometries:
                if run: action_guard(config, run)
                geometries[shape] = generate_continuous_morph_geometry_and_structure(shape, row['x_m'],
                    guard(row['geometry_dir']), allow_run=run)
            prepare_structure(config, row, geometries[shape], run=run)
            case = Path(row['case_dir'])
            for leaf, deck in (('sol103', 'main_sol103.bdf'), ('sol101', 'main_sol101.bdf')):
                if not base.native_complete(case / leaf, deck): tasks.append(task(case / leaf, deck, [Path(deck).with_suffix('.op2').name]))
            if not base.native_complete(case / 'sol103', 'main_sol103.bdf'): continue
            recover_modal(config, row)
            cfg = case_config(config, row)
            for mach in row['machs']:
                if mach > 4: continue
                directory = case / ('gaf_sub7_Ma' + base.mach_tag(mach))
                if accepted(directory): continue
                prepare_gaf(cfg, case, mach, 7)
                for item in prepare_shards(cfg, row['case_id'], mach, 7):
                    directory = guard(D5 / 'nastran_sub7' / item['relative_case'].split('/', 1)[1])
                    if not base.gaf_complete(directory, shard=True, require_state=True):
                        tasks.append(task(directory, 'main_sol145.bdf', base.gaf_outputs(shard=True)))
    previous = D5 / 'results_analysis/manifest.json'
    if previous.is_file():
        tasks += [r for r in read_json(previous)['tasks'] if Path(r['relative_case']).name.startswith('pk_sub') and not task_complete(r)]
    manifest = dict(schema='ch5_v2_d5_manifest_v1', cases=rows, tasks=tasks, wave=base.task_wave(tasks))
    write_json(D5 / 'results_analysis/manifest.json', manifest); description()
    return manifest


def task(directory, deck, required):
    return dict(relative_case=guard(directory).relative_to(V2_OUTPUT.resolve()).as_posix(), deck=deck, required=required)


def task_complete(item):
    directory = guard(V2_OUTPUT / item['relative_case'])
    if directory.name.startswith('pk_sub'): return base.pk_complete(directory, directory.with_name(directory.name.replace('pk_', 'gaf_', 1)))
    if directory.parent.name.endswith('_shards'):
        assembled = directory.parent.with_name(directory.parent.name.removesuffix('_shards'))
        return accepted(assembled) or base.gaf_complete(directory, shard=True, require_state=True)
    return base.native_complete(directory, item['deck'])


def case_config(config, row):
    return dict(config, m2_output_dir=str(D5 / 'nastran_sub7'), source_case=row['case_dir'],
                output_dir=str(Path(row['case_dir']) / 'results_analysis'), rfa=dict(config['rfa'], lag_counts=list(LAGS)))


def recover_modal(config, row):
    private = bound_module(d4, dict(guard=guard, write_json=write_json))
    case = guard(row['case_dir'])
    if not private.modal_cached('d4', case, row['hardware']):
        private.recover_modal_stage(config, 'd4', case, row['hardware'])
    summary = read_json(case / 'results_analysis/modal_baseline_summary.json')
    require(d4.pure_parity_ok(summary['selected_counts']) and summary['readiness'] == 'PASS' and
            summary['wrbm']['status'] == 'PASS', 'Require 12 pure S/A modes, modal and WRBM PASS.')


def nastran_run(config, *, run=False, collect=False, nodes=('3389', '6002'), limits=None):
    action_guard(config, run)
    from Nastran.ch5_rt_ase.dual_node_runner import submit_batch, collect_batch
    manifest = read_json(D5 / 'results_analysis/manifest.json'); tasks = manifest['tasks']
    require(tasks, 'No pending Nastran tasks; prepare/postprocess first.')
    for item in tasks: guard(V2_OUTPUT / item['relative_case'])
    caps = d4.worker_limits(list(nodes), base.task_wave(tasks), limits)
    batches = d4.partition_tasks(tasks, list(nodes), caps); receipts = []
    for node, batch in batches.items():
        if not batch: continue
        if collect: receipts.extend(collect_batch(node, V2_OUTPUT, '', batch, profile='ch5_v2'))
        else: receipts.append(submit_batch(node, V2_OUTPUT, '', batch, 'd5_native_' + manifest['wave'], smp=1,
            max_workers=caps[node], memory=config['remote']['memory_per_job'], timeout_seconds=config['remote']['timeout_seconds'],
            run=True, solver_enabled=True, profile='ch5_v2'))
    result = dict(status='COLLECTED' if collect else 'SUBMITTED', receipts=receipts, partitions={n: len(v) for n, v in batches.items()})
    write_json(D5 / 'results_analysis/remote_status.json', result)
    return result


def accepted(directory, piston=False):
    directory = guard(directory)
    for name in ('physical_gaf.npz', 'validated_hybrid_packet.mat'):
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0: return False
    for name in ('rfa_final_validation.json', 'piston_PK_validation.json' if piston else 'RFA_native_PK_validation.json'):
        path = directory / name
        if not path.is_file() or read_json(path).get('status') != 'PASS': return False
    return True


def cleanup_op4(directory):
    directory = guard(directory)
    require((D5 / 'nastran_sub7').resolve() in directory.parents and re.fullmatch(r'gaf_sub7_Ma(?:0p6|1p4|4p0)', directory.name),
            'OP4 cleanup is limited to a D5 sub7 GAF condition.')
    if not accepted(directory): return 0
    shards = guard(directory.with_name(directory.name + '_shards'))
    paths = [guard(p) for p in shards.glob('k[0-9][0-9]/*.op4')
             if p.parent.name in {f'k{i:02d}' for i in range(1, 29)}]
    require(all(shards in p.parents and p.suffix == '.op4' and p.is_file() for p in paths), 'Unsafe shard OP4 target.')
    for path in paths: path.unlink()
    return len(paths)


def piston(config, row, mach, *, same_source=False, run=False):
    case = guard(row['case_dir'])
    calibration_shape = 'M00_ref_S' if same_source or row['shape'] == 'BND_01' else row['shape']
    native = calibration_shape != 'M00_ref_S'
    refs = reference(config, row, native=native, run=run)
    calibration = read_json(D5 / 'results_analysis/d5_piston_calibration.json') if native else None

    def shape_calibration(c, shape, m):
        if not native: return base.shape_calibration(c, 'M00_ref_S', m)
        item = next(r for r in calibration['cases'] if r['shape'] == shape and r['mach'] == m)
        require(np.isfinite([item['k_wing'], item['k_vtail']]).all(), 'Nonfinite native piston calibration.')
        return item, str(D5 / 'results_analysis/d5_piston_calibration.json')

    original_read = base.read_json
    private = bound_module(base, dict(write_json=write_json, shape_calibration=shape_calibration,
        read_json=lambda p: refs if Path(p).name == 'rigid_reference.json' else original_read(p)))
    if same_source:
        source = inspect.getsource(base.calibrated_piston)
        source = replace_once(source, "directory = case / f'piston_Ma{mach_tag(mach)}'", "directory = case / f'piston_Ma{mach_tag(mach)}_surrogate'")
        exec(compile(source, '<D5 piston adapter>', 'exec'), private.__dict__)
    private.calibrated_piston(config, case, dict(row, shape=calibration_shape), mach)
    directory = case / ('piston_Ma' + base.mach_tag(mach) + ('_surrogate' if same_source else ''))
    write_json(directory / 'calibration_source.json', dict(shape=row['shape'], calibration_shape=calibration_shape,
        alpha_source='native_fluent' if native else 'D4_surrogate', x_ref_basic_m=10.))
    return directory


def recover_condition(config, row, mach, *, same_source=False, run=False):
    from Nastran.ch5_rt_ase.sharded_gaf import assemble_shards
    from Nastran.ch5_rt_ase.m2_fit import fit_case, finalize_case, audit_rfa_cache_entry
    from Nastran.ch5_rt_ase.postprocess import prepare_pk_replay
    from Nastran.ch5_rt_ase.native_checks import validate_replay, rfa_native_pk, piston_pk_check
    case = guard(row['case_dir']); cfg = case_config(config, row)
    directory = case / (('gaf_sub7_Ma' if mach <= 4 else 'piston_Ma') + base.mach_tag(mach) + ('_surrogate' if same_source else ''))
    if (directory / 'physical_gaf.npz').is_file(): base.invalidate_geometry_fit(case, directory, 7)
    if accepted(directory, piston=mach >= 8) and audit_rfa_cache_entry(directory, config=cfg, require_training_msp=mach <= 4)['reusable']:
        if mach <= 4: cleanup_op4(directory)
        return directory, None
    if mach <= 4:
        shards = directory.with_name(directory.name + '_shards')
        if not all(base.gaf_complete(shards / f'k{i:02d}', shard=True, require_state=True) for i in range(1, 29)):
            return None, None
        if not (directory / 'physical_gaf.npz').is_file(): assemble_shards(cfg, row['case_id'], mach, 7)
    elif not (directory / 'physical_gaf.npz').is_file():
        directory = piston(config, row, mach, same_source=same_source, run=run)
    base.invalidate_geometry_fit(case, directory, 7)
    hold = fit_case(directory, True, cfg, ranks=LAGS)
    require(hold['status'] == 'HOLDOUT_PASS_PENDING_FINAL_BLIND', 'MS-RFA holdout failed: ' + hold['status'])
    final = finalize_case(cfg, directory)
    require(final['status'] == 'PASS', 'MS-RFA final validation failed: ' + final['status'])
    if mach <= 4:
        replay = case / ('pk_sub7_Ma' + base.mach_tag(mach))
        if not base.pk_complete(replay, directory):
            prepare_pk_replay(cfg, row['case_id'], mach, 7)
            return None, task(replay, 'main_sol145.bdf', ['main_sol145.op2'])
        require(validate_replay(cfg, replay)['status'] == 'PASS', 'Native SOL145 replay failed.')
        require(rfa_native_pk(cfg, directory, 7)['status'] == 'PASS', 'RFA/native PK agreement failed.')
        cleanup_op4(directory)
    else: require(piston_pk_check(cfg, directory)['status'] == 'PASS', 'Piston analytic PK check failed.')
    return directory, None


def recover_job(config, row, mach, run):
    with native_scope():
        directory, replay = recover_condition(config, row, mach, run=run)
        alternate = None
        requires_alternate = row['candidate_id'] == 'D3_02' and row['shape'] != 'BND_01' and mach >= 8
        if directory and requires_alternate:
            alternate, _ = recover_condition(config, row, mach, same_source=True, run=run)
        state = dict(case_id=row['case_id'], mach=mach, status='PENDING_GAF_OR_PK')
        if directory is None or (requires_alternate and alternate is None): return state, None, replay
        state['status'] = 'PASS'; case = Path(row['case_dir'])
        evaluation = dict(row, mach=mach, packet_path=str(directory / 'validated_hybrid_packet.mat'),
            surrogate_packet_path=str((alternate or directory) / 'validated_hybrid_packet.mat'),
            modal_path=str(case / 'results_analysis/modal_basis.mat'),
            stress_path=str(case / 'results_analysis/native_modal_stress.mat'),
            static_path=str(case / 'results_analysis/native_static_checks.json'))
        return state, evaluation, replay


def nastran_postprocess(config, *, run=False, workers=1):
    from Nastran.ch5_rt_ase.d3_hardware import static_checks
    require(1 <= workers <= 16, 'MS-RFA workers must be in 1..16.')
    manifest = read_json(D5 / 'results_analysis/manifest.json'); statuses, evaluations, pending, jobs = [], [], [], []
    with native_scope():
        for row in manifest['cases']:
            case = guard(row['case_dir'])
            if not all(base.native_complete(case / leaf, deck) for leaf, deck in
                       (('sol103', 'main_sol103.bdf'), ('sol101', 'main_sol101.bdf'))):
                statuses.append(dict(case_id=row['case_id'], status='PENDING_NATIVE_STRUCTURE')); continue
            recover_modal(config, row)
            target = case / 'results_analysis/native_static_checks.json'
            if not base.stress_recovery_cached(case, case / 'sol101/main_sol101.op2', 5) or not target.is_file():
                require(static_checks(config, case)['status'] == 'PASS', 'Five-subcase SOL101 stress closure failed.')
            require(read_json(target)['status'] == 'PASS', 'Native static gate failed.')
            if row['shape'] != 'BND_01' and any(m >= 8 and not
                (case / ('piston_Ma' + base.mach_tag(m)) / 'physical_gaf.npz').is_file() for m in row['machs']):
                reference(config, row, native=True, run=run)
            jobs.extend((row, mach) for mach in row['machs'])
        # Spawn after setting BLAS environment: each child imports NumPy with one thread.
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [(row, mach, pool.submit(recover_job, config, row, mach, run)) for row, mach in jobs]
            for row, mach, future in futures:
                try:
                    state, evaluation, replay = future.result()
                except (ValueError, OSError) as error:
                    state, evaluation, replay = dict(case_id=row['case_id'], mach=mach, status='FAIL', reason=str(error)), None, None
                statuses.append(state)
                if evaluation: evaluations.append(evaluation)
                if replay: pending.append(replay)
    kept = [t for t in manifest['tasks'] if not task_complete(t)]
    manifest['tasks'] = list({t['relative_case']: t for t in kept + pending}.values()); manifest['wave'] = base.task_wave(manifest['tasks'])
    write_json(D5 / 'results_analysis/manifest.json', manifest)
    ready = len(evaluations) == 21
    failed = sum(r['status'] == 'FAIL' for r in statuses)
    status = 'READY_MATLAB' if ready else 'FAILED_NATIVE' if failed else 'PENDING_NATIVE'
    write_json(D5 / 'results_analysis/evaluator_input.json', dict(schema='ch5_v2_eval_input_v1', cases=evaluations,
        status=status, complete=ready))
    result = dict(status=status, accepted=len(evaluations), failed=failed, expected=21, cases=statuses)
    write_json(D5 / 'results_analysis/analysis_summary.json', result); description()
    return result


def fluent_inputs(config):
    handoff = read_json(config['handoff']); shapes = candidates(config)[:6]; meta = {'configs': {}}; points = []
    for gid, shape in enumerate(shapes, 1):
        mass = read_json(D5 / 'nastran_sub7' / ('D3_02_' + shape['shape']) / 'hardware_mass_properties.json')
        mass = dict(mass, mass_ns_kg=4000.)
        meta['configs'][shape['shape']] = dict(mass_properties=mass, symmetry_audit=dict(abs_y_cg_m=abs(mass['cg_total_basic_m'][1])))
        for mach in shape['machs']:
            seed = next(s for s in handoff['strategies']['M00_ref_on_S']['per_mach'] if s['Mach'] == mach)
            points.append(dict(geometry_id=gid, config_name=shape['shape'], strategy_key='D5_native', Mach=mach,
                x_m=dict(zip(MORPH_KEYS, shape['x_m'])), weights=seed['weights'], step8_entry=seed))
    return handoff, meta, points


@contextlib.contextmanager
def fluent_backend(config):
    """Private Step-9 namespace plus its reversible in-process helper bindings."""
    from Nastran import ch4_v2_step9_fluent as upstream
    root = guard(D5 / 'fluent_60cases'); val = guard(D5 / 'sculptor_cbaero'); results = guard(root / 'results_analysis')
    original_spec = upstream.get_ch4_v2_fluent_node_spec

    def node_spec(node, **kwargs):
        require(node in ('3389', '6002'), 'Only the two authorized Fluent nodes are supported.')
        return dict(original_spec(node, **kwargs), remote_root=remote_root())

    updates = dict(VAL_ROOT=val, FLUENT_ROOT=root, STEP9_DIR=guard(D5 / 'fluent_60cases'), STEP9_RESULTS=results,
        STEP8_DIR=guard(D5 / 'nastran_sub7'), CH4_V2_RESULTS_DIR=results,
        CH4_V2_STEP9_VAL_ROOT=val, CH4_V2_STEP9_FLUENT_ROOT=root, CH4_V2_STEP9_RESULTS_DIR=results,
        CH4_V2_STEP9_FLUENT_SPECS={n: node_spec(n) for n in ('3389', '6002')},
        GEOM_MAP=tuple((i, r['shape'], 'D5_native', tuple(r['machs'])) for i, r in enumerate(candidates(config)[:6], 1)),
        get_ch4_v2_fluent_node_spec=node_spec, ch4_v2_step9_output_path=guard, ch4_v2_output_path=guard,
        ch4_v2_step9_asset_path=lambda path, **kwargs: guard(path),
        adopted_ch4_v2_points=lambda *args, **kwargs: fluent_inputs(config),
        _run_matlab_eval=lambda *args, **kwargs: None)
    private = bound_module(upstream, updates)
    # Newly morphed zero surfaces are checked against their own D5 source, never Step 8.
    def verify_zero(p):
        from project_io.cbaero_fem_reader import read_native_msh
        out = {}
        for shape in p.shapes(False):
            name = next(r['shape'] for i, r in enumerate(candidates(config)[:6], 1) if i == shape['id'])
            original = D5 / 'sculptor_struct' / name / (name + '.msh')
            a, b = read_native_msh(original), read_native_msh(shape['msh'])
            require(a.xyz.shape == b.xyz.shape, 'D5 zero-surface topology differs.')
            error = float(np.max(abs(a.xyz - b.xyz))); require(error < 1e-6, 'D5 zero surface differs from own structure.')
            out[name] = error
        return out
    private._verify_zero_meshes_against_step8_v2 = verify_zero
    orig_iso = private.isolated_v2_pipeline

    @contextlib.contextmanager
    def isolated_with_templates(*args, **kwargs):
        with orig_iso(*args, **kwargs) as bundle:
            b_mod, _doe_mod, p_mod = bundle[0], bundle[1], bundle[2]
            saved_p = {}
            if hasattr(p_mod, 'base') and hasattr(p_mod, 'DATA'):
                old_ctrl = p_mod.base.DEFAULT_ROOT / (p_mod.base.DEFAULT_ROOT.name + '_0') / 'CBAERO/H10km_Ma0p6' / (p_mod.base.DEFAULT_ROOT.name + '_0_H10km_Ma0p6.cbaero')
                if not old_ctrl.is_file():
                    saved_p['prepare_cbaero'] = p_mod.prepare_cbaero
                    p_mod.prepare_cbaero = b_mod.specialize(p_mod.prepare_cbaero, [
                        ("old_h={.6:10.,1.4:15.,4.:30.,8.:40.,12.:50.}[ma]", "old_h={.6:5.,1.4:13.,4.:29.,8.:44.,12.:52.}[ma]"),
                        ("control=base.DEFAULT_ROOT/(base.DEFAULT_ROOT.name+'_0')/'CBAERO'/tag/(base.DEFAULT_ROOT.name+'_0_'+tag+'.cbaero')",
                         "control=DATA/'MA37B_RT_DOE_Base_61/MA37B_RT_DOE_Base_61_0/CBAERO'/tag/('MA37B_RT_DOE_Base_61_0_'+tag+'.cbaero')"),
                    ])
                if not (p_mod.DATA / 'MA37B_DOE_Base_New/FastPanel_reference/reference.stp').is_file():
                    saved_p['prepare_fastpanel'] = p_mod.prepare_fastpanel
                    raw_fp = inspect.getclosurevars(p_mod.prepare_fastpanel).nonlocals.get('original_fastpanel', p_mod.prepare_fastpanel)
                    p_mod.prepare_fastpanel = b_mod.specialize(raw_fp, [
                        ("    reference=DATA/'MA37B_DOE_Base_New/FastPanel_reference/reference.stp'\n"
                         "    raw=reference.read_text(encoding='ascii')\n"
                         "    old_count=native.mesh_signature(reference.with_suffix('.msh'))[1]\n"
                         "    zero=shapes()\n"
                         "    surface=fp.mesh_points(zero[0]['msh'])\n"
                         "    text=adapt_triangle_arrays(raw,old_count,14810)\n"
                         "    text,logs=remap_wake(text,surface)\n"
                         "    text,edge_logs=remap_kutta_edges(text,logs,read_native_msh(reference.with_suffix('.msh')),\n"
                         "                                   read_native_msh(zero[0]['msh']))",
                         "    reference=DATA/'MA37B_RT_Base_FastPanel_Beta_Ma0p6/MA37B_RT_DOE_Base_61_0/MA37B_RT_DOE_Base_61_0_FastPanel.stp'\n"
                         "    text=reference.read_text(encoding='ascii')\n"
                         "    zero=shapes()\n"
                         "    surface=fp.mesh_points(reference.with_suffix('.msh'))\n"
                         "    logs,edge_logs=[],[]"),
                        ("path=FAST/shape['name']/(shape['name']+'_FastPanel.cbaero')",
                         "path=FAST/('G%d'%shape['id'])/('G%d_FastPanel.cbaero'%shape['id'])"),
                    ])
            try:
                yield bundle
            finally:
                for k, v in saved_p.items():
                    setattr(p_mod, k, v)

    private.isolated_v2_pipeline = isolated_with_templates
    # Stop the mature collector before its Chapter-4 recalibration/SOL101/report/handoff tail.
    source = inspect.getsource(upstream.run_stage_b)
    marker = '    handoff, step8_meta, points = adopted_ch4_v2_points()'
    require(source.count(marker) == 1, 'Upstream Fluent collection seam changed.')
    source = source.split(marker)[0] + "    return dict(status='COLLECTED', cases=len(all_rows), models=len(all_models))\n"
    start = source.index('    if plots_only:'); end = source.index('    split = _read_json(', start)
    source = source[:start] + "    _require(not plots_only, 'D5 collector does not render Chapter 4 reports.')\n\n" + source[end:]
    exec(compile(source, '<D5 Fluent collector>', 'exec'), private.__dict__)
    saved_path, saved_env = list(sys.path), os.environ.get('PYTHONPATH')
    try:
        yield private
    finally:
        sys.path[:] = saved_path
        if saved_env is None: os.environ.pop('PYTHONPATH', None)
        else: os.environ['PYTHONPATH'] = saved_env


def export_fluent(config, models, cases, wall_forces):
    from Nastran.ch4_v2_step9_fluent import COEF_COLS, WALL_ZONES_12
    from Nastran.ch4_aero_static import compute_ch4_fluent_piston_calibration
    expected = fluent_plan(config); lookup = {r['case_id']: r for r in cases}
    require(len(cases) == len(lookup) == 60 and set(lookup) == {r['case_id'] for r in expected}, 'Incomplete Fluent case set.')
    require(all(r['status'] == 'MONITOR_CONVERGED' for r in cases), 'All 60 Fluent cases must be monitor-converged.')
    require(set(wall_forces) == set(lookup) and all(set(w['zone_fz_basic_N']) == set(WALL_ZONES_12)
            and np.isfinite(list(w['zone_fz_basic_N'].values())).all() for w in wall_forces.values()), 'Require finite 12-zone forces for all 60 cases.')
    pairs = {(int(r['geometry_id']), float(r['mach'])) for r in expected}
    require(len(models) == 10 and {(int(r['geometry_id']), float(r['mach'])) for r in models} == pairs, 'Require ten unique 21-coefficient groups.')
    shapes = candidates(config)[:6]; payload, calibration = [], []
    for model in models:
        gid, mach = int(model['geometry_id']), float(model['mach']); shape = shapes[gid - 1]['shape']
        ref = next(r for r in cases if int(r['geometry_id']) == gid and float(r['mach']) == mach and r['state'] == 'REF')
        hw = read_json(D5 / 'nastran_sub7' / ('D3_02_' + shape) / 'hardware_mass_properties.json')
        vector = [float(model.get(k + '_per_rad', model.get(k))) for k in COEF_COLS]
        require(np.isfinite(vector).all(), 'Nonfinite native aerodynamic coefficient.')
        item = dict(config_name=shape, Mach=mach, alpha_ref_deg=float(model['alpha_ref_deg']),
            sref_m2=float(ref['sref_m2']), cref_m=float(ref['cref_m']), bref_m=float(ref['bref_m']),
            bare_mass_kg=hw['bare_mass_kg'], moment_origin_basic_m=[float(ref['moment_ref_' + k + '_BASIC_m']) for k in 'XYZ'], native_aero=vector)
        payload.append(item)
        if mach >= 8:
            cache = dict(np.load(D5 / 'nastran_sub7' / ('D3_02_' + shape) / 'aero_sub7/aero_geometry_cache.npz', allow_pickle=False))
            condition = next(c for c in config['conditions'] if c['mach'] == mach)
            cal = compute_ch4_fluent_piston_calibration(cache, mach=mach, q_pa=condition['q_nom_Pa'],
                cg_basic_m=hw['cg_total_basic_m'], alpha_ref_rad=np.deg2rad(item['alpha_ref_deg']),
                sref=item['sref_m2'], cref=item['cref_m'], bref=item['bref_m'], rigid_aero_21=vector,
                origin_basic_m=item['moment_origin_basic_m'])
            require(np.isfinite([cal['k_wing'], cal['k_vtail']]).all(), 'Nonfinite piston calibration.')
            calibration.append(dict(shape=shape, mach=mach, k_wing=cal['k_wing'], k_vtail=cal['k_vtail'], source='D5_native_fluent', x_ref_basic_m=10.))
    require(len(calibration) == 4, 'Require four shape-specific high-Mach calibrations.')
    write_json(D5 / 'results_analysis/d5_native_fluent_input.json', dict(complete=True, cases=payload, source='Fluent 24.1 / 60 monitor-converged cases'))
    write_json(D5 / 'results_analysis/d5_piston_calibration.json', dict(complete=True, cases=calibration))
    return dict(status='PASS', cases=60, native_pairs=10, piston_calibrations=4)


def fluent_action(config, action, *, run=False, workers=4, max_workers_3389=None):
    action_guard(config, run)
    with native_scope(), fluent_backend(config) as backend:
        if action == 'fluent-stage-a': result = backend.run_stage_a_local(workers, skip_matlab=True)
        elif action == 'fluent-package': result = backend.run_fluent_package(max_workers_3389=max_workers_3389)
        elif action == 'fluent-preflight': result = backend.run_preflight_dual_nodes()
        elif action == 'fluent-deploy': result = backend.run_deploy(max_workers_3389=max_workers_3389)
        elif action == 'fluent-status': result = backend.run_status()
        elif action == 'fluent-collect':
            backend.run_stage_b(run_sol101=False, skip_matlab=True)
            ra = D5 / 'fluent_60cases/results_analysis'
            with (ra / 'native_fluent_coefficients.csv').open(encoding='utf-8-sig', newline='') as stream: cases = list(csv.DictReader(stream))
            with (ra / 'native_fluent_model_coefficients.csv').open(encoding='utf-8-sig', newline='') as stream: models = list(csv.DictReader(stream))
            result = export_fluent(config, models, cases, read_json(ra / 'native_fluent_wall_forces_12zones.json')['cases'])
        else: raise ValueError('Unknown Fluent action.')
    description()
    return result or dict(status='LOCAL_STAGE_A_COMPLETE')


def evaluation_manifests(config):
    state = read_json(D5 / 'results_analysis/evaluator_input.json')
    require(state['complete'] and state['status'] == 'READY_MATLAB' and len(state['cases']) == 21, 'All 21 native sub7 conditions required.')
    expected = {(r['case_id'], m) for r in plan(config) for m in r['machs']}
    actual = [(r['case_id'], r['mach']) for r in state['cases']]
    require(len(set(actual)) == 21 and set(actual) == expected, 'Duplicate or missing accepted D5 condition.')
    aerodynamic = read_json(D5 / 'results_analysis/d5_native_fluent_input.json')
    pairs = {(r['shape'], m) for r in candidates(config)[:6] for m in r['machs']}
    require(aerodynamic['complete'] and len(aerodynamic['cases']) == 10 and
        {(r['config_name'], r['Mach']) for r in aerodynamic['cases']} == pairs and
        all(len(r['native_aero']) == 21 and np.isfinite(r['native_aero']).all() for r in aerodynamic['cases']),
        'Complete 60-case Fluent collection / ten finite native coefficient groups required.')
    native = [r for r in state['cases'] if r['shape'] != 'BND_01']
    surrogate = [dict(r, packet_path=r['surrogate_packet_path']) for r in state['cases'] if r['candidate_id'] == 'D3_02']
    require(len(native) == 20 and len(surrogate) == 11, 'D5 evaluator matrix differs from 20/11 conditions.')
    return {'native_fluent': dict(schema='ch5_v2_eval_input_v1', stage='d5-native', cases=native),
            'surrogate_source': dict(schema='ch5_v2_eval_input_v1', stage='d5-surrogate', cases=surrogate)}


def matlab_local(config, *, run=False, workers=10, executable=MATLAB):
    action_guard(config, run); require(1 <= workers <= 16, 'Local MATLAB workers must be in 1..16.')
    scales = frozen_normalization(config)
    manifests = evaluation_manifests(config); adapter = prepare_adapter(config)
    for kind, manifest in manifests.items():
        folder = guard(D5 / 'results_analysis' / kind); folder.mkdir(parents=True, exist_ok=True)
        source = write_json(folder / 'evaluator_input.json', manifest); current = runtime_config(config)
        current['d5_aero_source'] = 'native_fluent' if kind == 'native_fluent' else 'surrogate'
        cfg = write_json(folder / 'config.json', current)
        expression = (f"addpath('{mq(ROOT / 'matlab')}'); setup_aeroctrlstruc(); addpath('{mq(adapter)}'); ")
        jobs = []
        for worker in range(min(workers, len(manifest['cases']))):
            indices = list(range(worker + 1, len(manifest['cases']) + 1, workers))
            suffix = f"run_ch5_rt_v2_d5_eval('{mq(cfg)}','{mq(source)}','{mq(folder / 'eval.json')}',CaseIndices=[{' '.join(map(str, indices))}]);"
            # Independent output paths avoid JSON writers racing; MAT checkpoints share only disjoint indices.
            suffix = suffix.replace(mq(folder / 'eval.json'), mq(folder / f'worker_{worker + 1}.json'))
            jobs.append((expression + suffix, folder / f'worker_{worker + 1}.log'))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_matlab, config, expr, log, run=True, executable=executable) for expr, log in jobs]
            for future in futures: future.result()
        target = D5 / 'results_analysis' / ('eval_' + kind + '.json')
        final = expression + f"run_ch5_rt_v2_d5_eval('{mq(cfg)}','{mq(source)}','{mq(folder / 'eval.json')}',CollectOnly=true);"
        run_matlab(config, final, folder / 'collect.log', run=True, executable=executable)
        result = read_json(folder / 'eval.json'); require(result['complete'], 'MATLAB collection remains partial.')
        expected = 800 if kind == 'native_fluent' else 132
        require(len(result['rows']) == expected, 'Unexpected controller/thermal/damping/command row count.')
        require(all(np.array_equal(result['normalization'][name], scales[name]) for name in ('w_ref_m', 'M_ref_Nm')),
                'MATLAB evaluation changed the frozen D2 scales.')
        write_json(target, result)
    description()
    return dict(status='D5_EVALUATED', native_conditions=20, surrogate_conditions=11)


def matlab_remote_inventory(config, manifests):
    paths = [*(p for p in ROOT.joinpath('matlab').rglob('*') if p.is_file() and p.suffix.lower() not in ('.op2', '.pyc', '.log', '.asv')),
             D5 / 'results_analysis/matlab/run_ch5_rt_v2_d5_eval.m',
             Path(config['_config_path']), *d4.TRUTHS,
             Path(config['m2_output_dir']) / 'results_analysis/eval.json',
             D5 / 'results_analysis/d5_native_fluent_input.json']
    for kind, manifest in manifests.items():
        folder = guard(D5 / 'results_analysis' / kind)
        paths.extend([folder / 'evaluator_input.json', folder / 'config_remote.json'])
        for item in manifest['cases']:
            paths.extend(Path(item[k]) for k in ('packet_path', 'modal_path', 'stress_path', 'static_path') if item.get(k))
    unique = sorted({p.resolve() for p in paths})
    require(all(p.is_file() and p.suffix.lower() != '.op2' and ROOT.resolve() in p.parents for p in unique),
            'D5 remote MATLAB sync permits repository non-OP2 files only.')
    return [dict(local=str(p), relative=p.relative_to(ROOT.resolve()).as_posix(), bytes=p.stat().st_size,
                 sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in unique]


def matlab_remote(config, *, run=False, status=False, collect=False, workers=16):
    action_guard(config, run)
    require(1 <= workers <= 24 and not (status and collect), 'Remote MATLAB workers must be 1..24; status/collect exclusive.')
    from Nastran.rt_common.cluster import ClusterNodeClient, get_node_spec
    ws = d4.WORKSPACE
    rel_ra = (D5 / 'results_analysis').resolve().relative_to(ROOT.resolve()).as_posix()
    with ClusterNodeClient(get_node_spec('6002', profile='ch5_v2'), remote_root=ws, local_output_guard=guard) as cli:
        if status:
            live = int(cli.command("pgrep -f '[d]5_remote_w' | wc -l").strip())
            nat = int(cli.command(f"find {shlex.quote(ws + '/' + rel_ra + '/native_fluent')} -maxdepth 1 -name 'eval_case_*.mat' 2>/dev/null | wc -l").strip())
            sur = int(cli.command(f"find {shlex.quote(ws + '/' + rel_ra + '/surrogate_source')} -maxdepth 1 -name 'eval_case_*.mat' 2>/dev/null | wc -l").strip())
            errs = cli.command(f"grep -lE 'Error in|Ch5V2:|Ch5RT:|Sign-in failed' {shlex.quote(ws + '/' + rel_ra)}/*/worker_*.log 2>/dev/null || true").strip()
            return dict(live=live, native_fluent=dict(completed=nat, expected=20),
                        surrogate_source=dict(completed=sur, expected=11), err_logs=errs.splitlines() if errs else [])
        scales = frozen_normalization(config)
        manifests = evaluation_manifests(config); prepare_adapter(config)
        if collect:
            for kind, expected_rows in (('native_fluent', 800), ('surrogate_source', 132)):
                rdir = f"{rel_ra}/{kind}"
                expr = (f"cd('{ws}'); addpath('matlab'); setup_aeroctrlstruc(); addpath('{ws}/{rel_ra}/matlab'); "
                        f"maxNumCompThreads(1); run_ch5_rt_v2_d5_eval('{rdir}/config_remote.json',"
                        f"'{rdir}/evaluator_input.json','{rdir}/eval.json',CollectOnly=true);")
                logf = f"{ws}/{rdir}/collect_remote.log"
                cli.command(f"cd {shlex.quote(ws)} && /opt/matlab/MATLAB/R2026b/bin/matlab -batch {shlex.quote(expr)} </dev/null > {shlex.quote(logf)} 2>&1; ec=$?; cat {shlex.quote(logf)}; exit $ec", timeout=1800)
                local_out = guard(D5 / 'results_analysis' / f'eval_{kind}.json')
                cli.download(f"{rdir}/eval.json", local_out)
                result = read_json(local_out)
                require(result.get('complete') is True and len(result['rows']) == expected_rows, f'Incomplete D5 remote collect for {kind}.')
                require(all(np.array_equal(result['normalization'][n], scales[n]) for n in ('w_ref_m', 'M_ref_Nm')), 'D2 scales drifted.')
            description()
            return dict(status='D5_EVALUATED_REMOTE', native_conditions=20, surrogate_conditions=11)
        for kind, manifest in manifests.items():
            folder = guard(D5 / 'results_analysis' / kind); folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / 'evaluator_input.json', manifest)
            current = runtime_config(config, remote=True)
            current['d5_aero_source'] = 'native_fluent' if kind == 'native_fluent' else 'surrogate'
            write_json(folder / 'config_remote.json', current)
        inventory = matlab_remote_inventory(config, manifests)
        live = int(cli.command("pgrep -f '[d]5_remote_w' | wc -l").strip())
        require(live == 0, f'Existing D5 MATLAB workers still running on 6002: {live}')
        for item in inventory:
            target = cli.remote_path(item['relative'])
            if cli.stat_size(item['relative']) == item['bytes']:
                if cli.command('sha256sum -- ' + shlex.quote(target)).split()[0] == item['sha256']:
                    continue
            cli.upload(item['local'], item['relative'])
        all_jobs = [(kind, idx) for kind in ('native_fluent', 'surrogate_source') for idx in range(1, len(manifests[kind]['cases']) + 1)]
        n_workers = min(workers, len(all_jobs))
        receipts = []
        for w in range(n_workers):
            shard = all_jobs[w::n_workers]
            lines = [f"cd('{ws}');", f"addpath('matlab'); setup_aeroctrlstruc(); addpath('{ws}/{rel_ra}/matlab'); maxNumCompThreads(1);"]
            for kind, idx in shard:
                rdir = f"{rel_ra}/{kind}"
                lines.append(f"run_ch5_rt_v2_d5_eval('{rdir}/config_remote.json','{rdir}/evaluator_input.json','{rdir}/worker_{w+1:02d}_{idx:02d}.json',CaseIndices=[{idx}],SingleThread=true,Resume=true);")
            m_rel = f"{rel_ra}/native_fluent/d5_remote_w{w+1:02d}.m"
            cli.upload_text('\n'.join(lines) + '\n', m_rel)
            pref = f"{ws}/{rel_ra}/native_fluent/pref_w{w+1:02d}"
            logf = f"{ws}/{rel_ra}/native_fluent/worker_{w+1:02d}.log"
            pidf = f"{ws}/{rel_ra}/native_fluent/worker_{w+1:02d}.pid"
            run_expr = f"run('{ws}/{m_rel}')"
            script = f"cd {shlex.quote(ws)}; mkdir -p {shlex.quote(pref)}; export MATLAB_PREFDIR={shlex.quote(pref)}; exec /opt/matlab/MATLAB/R2026b/bin/matlab -batch {shlex.quote(run_expr)}"
            cli.command(f"nohup bash -c {shlex.quote(script)} > {shlex.quote(logf)} 2>&1 < /dev/null & echo $! > {shlex.quote(pidf)}")
            receipts.append(dict(worker=w + 1, jobs=shard))
        out = dict(status='SUBMITTED_REMOTE_6002', workers=n_workers, total_conditions=len(all_jobs), receipts=receipts)
        write_json(D5 / 'results_analysis/matlab_remote_status.json', out)
        return out


def description():
    state_path = D5 / 'results_analysis/analysis_summary.json'
    status = read_json(state_path)['status'] if state_path.is_file() else 'PREPARED' if (D5 / 'results_analysis/manifest.json').is_file() else 'PENDING_PREPARATION'
    text = ('采用父级任务：第五章v2 D5全原生双源回代；规划13个双硬件结构算例、21个工况；网格sub7、19-patch。\n'
        '验收：MS-RFA RMS<=1%、点误差<=5%、原生PK MAC>=0.99；完整PK门限沿用配置。当前状态：' + status + '。\n'
        '评价位置：results_analysis/eval_native_fluent.json与eval_surrogate_source.json；综合报告位于../m6_synthesis/results_analysis。\n'
        '输入引用：D4 d5_backsub_plan.json→7个连续几何；D2 eval.json→冻结归一化尺度；第3章65点刚性代理/第4章静弹代理→离线配平与参考覆盖；本任务新60例Fluent→21系数及外形活塞标定。\n\n' +
        __doc__ + '\n\n' + build_parser().format_help() +
        '\n顺序：check → nastran-prepare → nastran-run/--collect → nastran-prepare（恢复自身模态并准备分片） → '
        'fluent-stage-a → fluent-package → fluent-preflight → fluent-deploy → fluent-status → fluent-collect → '
        'nastran-run/--collect → nastran-postprocess（准备PK后重复提交/回收/后处理） → matlab-local → d6-report。\n'
        'nastran_sub7：13个自身硬件结构、21工况，SOL101固定五个SID101–105；双硬件共享sculptor_struct中的7份连续原始几何。\n'
        '低马赫28分片、sub7、19-patch；MS-RFA阶次12/16/20/24/28/32/36及原验收门限不变；nastran-postprocess --workers N以独立进程并行拟合，四类BLAS线程变量均为1；通过物理GAF/RFA/原生PK后自动仅清理对应分片OP4。\n'
        '原生评估20工况×5控制器×2热层×2阻尼×2指令=800行；同源代理11×3×2×2×pulse=132行。'
        'C1采用C1_opt公平64候选；其余控制器同预算，热层/阻尼/step重放。名义T177_2024T3，极端热剖面[70,70,56,35,35]GPa，强度独立；D2尺度及Ma12覆写来自原配置。\n'
        '高马赫同源代理另存M00标定包，原生回代使用外形专属Fluent标定包；BND_01保持D4同源。'
        '参考配平和后处理可能需要本机MATLAB，此时同样要求--run与solver_enabled=true。\n'
        '所有相对CLI路径以当前工作目录为基准；默认配置路径见--help；不读取新的凭据文件。'
        '远端认证环境变量沿用MA37B_SSH_PASSWORD；集群节点资源从cluster_nodes.json读取，Fluent远端根强制D5专属路径。\n'
        '例：python -B -m Nastran.ch5_rt_ase.ch5_v2_d5_pipeline nastran-run --run --nodes 3389 6002 --node-workers 3389=32 --node-workers 6002=8\n'
        '回收追加--collect且节点/并发与提交一致；已有验收资产复用，失败资产保留；不提供覆盖重算开关。'
        ' --node-workers采用NODE=N，可重复但同一节点不能重复，须属于--nodes；3389范围1..32，6002在GAF/混合波次为1..8，其余波次为1..32。'
        ' --max-workers-3389只用于Fluent打包/部署，省略时按实时许可自动选择4路×56核或3路×72核；许可不足时降为1/2路，6002固定1路最多68核。'
        '外部运行均须另行开启配置，当前check不写文件。正常退出0，参数/依赖/验收错误2，数值状态见analysis_summary.json。\n')
    write_text(D5 / '任务说明.txt', text)
    for folder in (D5 / 'results_analysis', D5 / 'fluent_60cases/results_analysis'):
        if folder.is_dir():
            write_text(folder / '文件说明.txt', '\n'.join(p.name + '：' + (
                '原生刚性气动21系数及参考尺寸。' if p.name == 'd5_native_fluent_input.json' else
                '工况、来源、验收状态或控制评价；单位见字段名。') for p in sorted(folder.iterdir()) if p.is_file() and p.name != '文件说明.txt') + '\n')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('command', nargs='?', default='check', choices=('check', 'nastran-prepare', 'nastran-run',
        'nastran-postprocess', 'fluent-stage-a', 'fluent-package', 'fluent-preflight', 'fluent-deploy', 'fluent-status',
        'fluent-collect', 'matlab-local', 'matlab-remote', 'd6-report'), help='Pipeline action; check never writes')
    parser.add_argument('--config', type=Path, default=V2_CONFIG, help='Frozen v2 JSON input; never modified')
    parser.add_argument('--run', action='store_true', help='External solver/SSH authorization; also requires solver_enabled=true')
    parser.add_argument('--collect', action='store_true', help='nastran-run/matlab-remote only: collect without submitting')
    parser.add_argument('--status', action='store_true', help='matlab-remote only: check remote checkpoint counts')
    parser.add_argument('--nodes', nargs='+', choices=('3389', '6002'), default=['3389', '6002'], help='Nastran nodes, same order for submit/collect')
    parser.add_argument('--node-workers', action='append', default=[], metavar='NODE=N', help='Repeatable Nastran concurrency; defaults3389=32/6002=8')
    parser.add_argument('--workers', type=int, default=None, help='Remote MATLAB1..24(default16), Local MATLAB1..16(default10), CBAERO1..8(default4), MS-RFA1..16(default1)')
    parser.add_argument('--max-workers-3389', type=int, choices=range(1, 5), default=None, help='Fluent package/deploy license concurrency cap; automatic if omitted')
    parser.add_argument('--matlab-bin', type=Path, default=MATLAB, help='Windows local MATLAB R2026b; matlab-local only')
    return parser


def main(argv=None):
    parser = build_parser(); args = parser.parse_args(argv)
    try:
        require(not args.collect or args.command in ('nastran-run', 'matlab-remote'), '--collect is only for nastran-run/matlab-remote.')
        require(not args.status or args.command == 'matlab-remote', '--status is only for matlab-remote.')
        require(args.workers is None or args.command in ('matlab-local', 'matlab-remote', 'fluent-stage-a', 'nastran-postprocess'), '--workers applies only to MATLAB/CBAERO/MS-RFA.')
        require(not args.node_workers or args.command == 'nastran-run', '--node-workers applies only to nastran-run.')
        require(args.max_workers_3389 is None or args.command in ('fluent-package', 'fluent-deploy'), 'Fluent cap is package/deploy only.')
        require(args.matlab_bin == MATLAB or args.command == 'matlab-local', '--matlab-bin applies only to matlab-local.')
        require(args.nodes == ['3389', '6002'] or args.command == 'nastran-run', '--nodes applies only to nastran-run.')
        limits = {}
        for value in args.node_workers:
            node, limit = value.split('=', 1); require(node not in limits, 'Duplicate node limit.'); limits[node] = int(limit)
        config = load_config(args.config); require(config['schema'] == 'ch5_rt_ase_v2', 'D5 requires the v2 configuration.')
        d4.validate_fit_contract(config)
        if args.command == 'check': result = check(config)
        elif args.command == 'nastran-prepare': result = nastran_prepare(config, run=args.run)
        elif args.command == 'nastran-run': result = nastran_run(config, run=args.run, collect=args.collect, nodes=args.nodes, limits=limits)
        elif args.command == 'nastran-postprocess': result = nastran_postprocess(config, run=args.run, workers=1 if args.workers is None else args.workers)
        elif args.command.startswith('fluent-'):
            workers = 4 if args.workers is None else args.workers; require(1 <= workers <= 8, 'CBAERO workers must be1..8.')
            result = fluent_action(config, args.command, run=args.run, workers=workers, max_workers_3389=args.max_workers_3389)
        elif args.command == 'matlab-local': result = matlab_local(config, run=args.run, workers=10 if args.workers is None else args.workers, executable=args.matlab_bin)
        elif args.command == 'matlab-remote': result = matlab_remote(config, run=args.run, status=args.status, collect=args.collect, workers=16 if args.workers is None else args.workers)
        else:
            from Nastran.ch5_rt_ase.ch5_v2_d6_report import render_report
            result = render_report(config)
        print(json.dumps(clean(result), ensure_ascii=False)); return 0
    except (ValueError, OSError, KeyError, StopIteration, subprocess.SubprocessError) as error:
        print(json.dumps(dict(status='ERROR', message=str(error)), ensure_ascii=False)); return 2


if __name__ == '__main__':
    raise SystemExit(main())
