"""冻结 RT Knee 的12区变构 DOE；默认只检查，--run执行所选阶段。"""
import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import run_ma37b_rt_knee_backsubstitution as reuse
from generate_max37b_doe import latin_hypercube
from Nastran.rt_common.cluster import get_node_spec, open_ssh_client

PROJECT = HERE.parent
DATA = PROJECT.parent/'ModelDesign/Aerodynamic_calculation'
ROOT = DATA/'MA37B_RT_Morph_DOE_61'
FLUENT = DATA/'MA37B_RT_Morph_DOE_Fluent_5Mach_6states'
FREEZE = PROJECT/'output/MA37B_RT_Base_knee_backsubstitution/results_analysis/x_b_star_rt.json'
REFERENCE = DATA/'MA37B_RT_Base_Knee_Validation'
NATIVE = DATA/'MA37B_RT_Base_Knee_Fluent_5Mach_6states'
_DEFAULT_REMOTE = get_node_spec('3389')['remote_roots']['fluent_morph_doe']
REMOTE = _DEFAULT_REMOTE
PARAMETERS = ('m_wing_SF_deg', 'm_wing_TW_deg', 'm_wing_HL')
BOUNDS = ((-40., 40.), (-15., 15.), (0., 2500.))
NODES = {}
for _node_id in ('3389', '6001', '6002'):
    _spec = get_node_spec(_node_id)
    _entry = dict(workers=int(_spec['fluent_workers']), nproc=int(_spec['fluent_nproc']),
                  reserve_cores=int(_spec['fluent_reserve_cores']), fluent_bin=_spec['fluent_bin'],
                  remote_root=_spec['remote_roots']['fluent_morph_doe'])
    if _spec.get('license_server'):
        _entry['license_server'] = _spec['license_server']
    NODES[_node_id] = _entry


def node_remote_root(node):
    if REMOTE != _DEFAULT_REMOTE:
        return REMOTE
    return NODES[str(node)]['remote_root']
STAGES = ('plan', 'geometry', 'mass', 'zero', 'reference', 'delta', 'fastpanel', 'coefficients',
          'fluent-prepare', 'fluent-deploy', 'fluent-status', 'fluent-extract', 'fluent-merge', 'check')
read, save, require = reuse.read, reuse.save, reuse.require


def frozen():
    value = read(FREEZE)
    require(value.get('freeze_status') == 'ACCEPTED' and
            value['native_backsubstitution_status'] == 'STAGE_B_FLUENT_R1_PASSED', 'Stage-B尚未冻结')
    require(value['x_s0_mm'] == [7, 7, 7, 5] and value['x_w_R_star'] ==
            dict(nonstructural_mass_kg=4000, basic_xyz_m=[8.55, 0, 0]), '冻结硬件口径不符')
    require([value['x_g_star_mm'][k] for k in ('Lhead', 'Hbody', 'Wbody')] ==
            [-529.2413116911972, 11.28417323822065, -299.6594620526876], '冻结外形不符')
    require(abs(value['native_structure']['bare_mass_kg']-31665.307232) < 1e-6, '冻结质量不符')
    return value


def samples():
    points = [[0., 0., 0.], *latin_hypercube(BOUNDS, 60, 42)]
    return [dict(id=i, name='M00_ref' if i == 0 else 'M%02d' % i,
                 **dict(zip(PARAMETERS, v)), reuse_only=i == 0) for i, v in enumerate(points)]


def select_fluent(rows=None):
    rows = samples() if rows is None else rows
    coords = {r['id']: tuple((r[k]-lo)/(hi-lo) for k, (lo, hi) in zip(PARAMETERS, BOUNDS)) for r in rows}
    selected = [0]
    # 从冻结参考点开始，逐点最大化与已选集合的最小归一化欧氏距离；同距取小编号。
    for _ in range(15):
        remaining = [i for i in sorted(coords) if i not in selected]
        score = lambda i: min(sum((a-b)**2 for a, b in zip(coords[i], coords[j])) for j in selected)
        selected.append(max(remaining, key=lambda i: (score(i), -i)))
    return selected[1:12], selected[12:16]


def selected_ids(subset):
    fit, validation = select_fluent()
    ids = fit+validation
    return ids if subset == 'fluent15' else ([i for i in range(1, 61) if i not in ids] if subset == 'rest45' else list(range(1, 61)))


def local_modules():
    global p, package
    import ma37b_rt_base_aero_pipeline as p
    import ma37b_rt_fluent_package as package


def shapes(delta=False):
    body = frozen()['x_g_star_mm']
    names = re.findall(r'(?m)^\t([A-Za-z_]\w*)\s*$', p.base.read_text(p.base.only_file(p.SOURCE, '.vol')))
    result = []
    for row in samples():
        for variant, de, da, dr in (p.VARIANTS if delta else (('Zero', 0., 0., 0.),)):
            sid = row['id']
            name = ROOT.name+'_'+str(sid)
            folder = ROOT/'Delta'/name/variant if delta else ROOT/name
            if delta:
                name += '_'+variant
            if sid == 0:
                folder = REFERENCE/'Delta'/variant if delta else REFERENCE/'Zero'
                name = 'MA37B_RT_Base_Knee'+('_'+variant if delta else '')
            values = dict.fromkeys(names, 0.)
            values.update(body)
            for key in PARAMETERS:
                for side in ('L_', 'R_'):
                    require(side+key in values, '12区变构控制组缺失：'+side+key)
                    values[side+key] = row[key]
            values.update(Elev_deg=de, L_aileron_deg=da, R_aileron_deg=-da, L_rudder_deg=dr, R_rudder_deg=dr)
            require(set(values) == set(names), 'Sculptor控制组不完整')
            result.append(dict(id=sid, name=name, folder=folder, variant=variant,
                parameters=tuple(body[c] for c in p.base.BODY_COLUMNS), values=values,
                msh=folder/(name+'.msh'), cas=folder/(name+'.cas'), delta_e=de, delta_a=da, delta_r=dr))
    return result


def mass_state(shape):
    if shape['id'] == 0:
        v = read(REFERENCE/'Zero/structure/results_analysis/mass_properties.json')
    else:
        v = read(ROOT/(ROOT.name+'_'+str(shape['id']))/'structure/results_analysis/mass_properties.json')
    require(v['status'] == 'PASS', '锁定结构未通过核验')
    require(abs(v['mass_kg']-frozen()['native_structure']['bare_mass_kg']) < 1e-6, '裸质量不守恒')
    return dict(bare_mass_kg=v['mass_kg'], nonstructural_mass_kg=4000., total_mass_kg=v['mass_kg']+4000.,
                cg_basic_m=v['cg_m'], inertia_cg_kg_m2=v['inertia_cg_components_kg_m2'])


@contextmanager
def isolated():
    fit, validation = select_fluent()
    old_config = p.config
    updates = dict(ROOT=ROOT, DELTA=ROOT/'Delta', FAST=ROOT/'FastPanel', FLUENT=FLUENT,
                   FIT=tuple(fit), VALIDATION=tuple(validation), shapes=shapes, mass_state=mass_state)
    updates['config'] = lambda: dict(old_config(), root=str(ROOT), fixed_body=frozen()['x_g_star_mm'])
    previous = {k: getattr(p, k) for k in updates}
    old_build, old_split, old_runner = package.build_plan, package.split_manifest, package.portable_runner
    try:
        for key, value in updates.items():
            setattr(p, key, value)
        package.build_plan = reuse.specialize(old_build, [('len(cases)!=480', 'len(cases)!=450'),
            ('len(geometries)!=64', 'len(geometries)!=60'), ('480例/64网格', '450例/60网格')])
        package.split_manifest = split_manifest
        def runner():
            source = old_runner()
            old = 'mode = fcntl.LOCK_SH if args.cluster_worker else fcntl.LOCK_EX'
            require(old in source, 'Fluent清单锁接口已变化')
            return source.replace(old, 'mode = fcntl.LOCK_SH if (args.cluster_worker or args.extract_only) else fcntl.LOCK_EX')
        package.portable_runner = runner
        yield
    finally:
        for key, value in previous.items():
            setattr(p, key, value)
        package.build_plan, package.split_manifest, package.portable_runner = old_build, old_split, old_runner


def split_manifest(cases):
    require(len(cases) == 450 and len({c['case_id'] for c in cases}) == 450, '须有450个独立工况')
    fit, validation = select_fluent()
    ids = fit+validation
    require({c['geometry_id'] for c in cases} == set(ids), 'Fluent15构型集合不符')
    nodes = {}
    for node, gids in (('3389', ids[:9]), ('6001', ids[9:12]), ('6002', ids[12:])):
        cfg = NODES[node]
        selected = [c for c in cases if c['geometry_id'] in gids]
        groups = {}
        for c in selected:
            groups.setdefault((c['geometry_id'], c['mach']), []).append(c['case_id'])
        require(len(selected) == len(gids)*30 and all(len(g) == 6 for g in groups.values()), '六状态组不完整')
        queues = [[] for _ in range(cfg['workers'])]
        for i, group in enumerate(groups.values()):
            queues[i % len(queues)].extend(group)
        nodes[node] = dict(geometry_ids=gids, cases=len(selected), meshes=sorted({c['mesh'] for c in selected}),
            workers=[dict(worker=i, nproc=cfg['nproc'], case_ids=q) for i, q in enumerate(queues)],
            fluent_bin=cfg['fluent_bin'], remote_root=cfg['remote_root'], reserve_cores=cfg['reserve_cores'])
        if cfg.get('license_server'):
            nodes[node]['license_server'] = cfg['license_server']
    assigned = [cid for s in nodes.values() for w in s['workers'] for cid in w['case_ids']]
    require(len(assigned) == len(set(assigned)) == 450 and set(assigned) == {c['case_id'] for c in cases}, '三节点重复或遗漏')
    return dict(nodes=nodes)


def validate_split(cases, split):
    by_id = {c['case_id']: c for c in cases}
    require(len(cases) == len(by_id) == 450 and set(split['nodes']) == set(NODES), '三节点清单规模不符')
    assigned, owners = [], {}
    for node, spec in split['nodes'].items():
        ids = [cid for w in spec['workers'] for cid in w['case_ids']]
        require(set(ids) <= set(by_id) and len(ids) == spec['cases'], '节点工况集合不符')
        require(sorted({by_id[cid]['mesh'] for cid in ids}) == sorted(spec['meshes']), '节点网格集合不符')
        require(sorted({by_id[cid]['geometry_id'] for cid in ids}) == sorted(spec['geometry_ids']), '节点构型集合不符')
        require([w['worker'] for w in spec['workers']] == list(range(NODES[node]['workers'])), 'worker编号不符')
        for w in spec['workers']:
            require(isinstance(w['nproc'], int) and not isinstance(w['nproc'], bool) and
                    1 <= w['nproc'] <= NODES[node]['nproc'], 'worker核数超出授权上限')
            for cid in w['case_ids']:
                c = by_id[cid]; key = (c['geometry_id'], c['mach'])
                require(owners.setdefault(key, (node, w['worker'])) == (node, w['worker']), '六状态组跨worker拆分')
        assigned.extend(ids)
    require(len(assigned) == len(set(assigned)) == 450 and set(assigned) == set(by_id), '三节点重复或遗漏')
    require(all(sum((c['geometry_id'], c['mach']) == key for c in cases) == 6 for key in owners), '六状态组不完整')
    return split


def geometry(ids):
    p.prepare_template()
    for delta in (False, True):
        root = ROOT/'Delta' if delta else ROOT
        root.mkdir(parents=True, exist_ok=True)
        p.base.prepare_geometry(dict(p.config(), root=str(root)), [s for s in shapes(delta) if s['id'] in ids], 600)
    for s in shapes()+shapes(True):
        if s['id'] in ids:
            require(p.native.mesh_signature(s['msh'])[:2] == (7407, 14810), '表面拓扑规模不符')
    count = sum(s['id'] != 0 and s['cas'].exists() and s['msh'].exists() for s in shapes()+shapes(True))
    save(ROOT/'results_analysis/geometry_summary.json', dict(status='PASS', new_surfaces=count,
        checked_shape_ids=ids, nodes=7407, triangles=14810, reference_reuse_only=True))


def prepare_mass_one(shape):
    global _mass_reference
    import numpy as np
    from pyNastran.bdf.bdf import read_bdf
    from config import ProjectConfig
    import verify_ma37b_rudder_twist as v
    from Nastran.locked_morph_dual import clone_hardware, protected_geometry, read_roles, write_conserved_input
    from Nastran.reference_material_mass import reference_element_masses, assign_reference_mass, mass_moments
    from Nastran.sculptor_material_map import transform_structure
    from Nastran.generated_structure_validation import check_model
    target = shape['folder']/'structure'
    analysis = target/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    state_path = analysis/'mass_properties.json'
    if state_path.is_file():
        old = read(state_path)
        require(old['status'] == 'PASS' and old['morph_parameters'] == {k: shape['values']['L_'+k] for k in PARAMETERS}, '已有结构输入不符')
        return old
    if '_mass_reference' not in globals():
        reference = read_bdf(REFERENCE/'Zero/structure/structure.bdf', xref=False, debug=False)
        roles = read_roles(REFERENCE/'Zero/structure/results_analysis/structural_property_roles.csv')
        cfg = ProjectConfig.from_json(PROJECT/'project_config_rudder_twist_7775.json')
        masses = reference_element_masses(reference)
        require(abs(math.fsum(masses.values())-frozen()['native_structure']['bare_mass_kg']) < 1e-6, '冻结BDF质量不符')
        base_containment, _, margins = v.containment(reference, cfg, roles, {})
        require(base_containment['wing_tail_rudder_failed_samples'] == 0, '冻结翼尾舵包容未通过')
        _mass_reference = reference, roles, cfg, masses, margins
    reference, roles, cfg, masses, margins = _mass_reference
    print('[结构映射] %d' % shape['id'], flush=True)
    field = v.load_field(p.base.only_file(p.SOURCE, '.vol'), shape['msh'].with_suffix('.def'))
    surface = v.verify_surface(v.read_native_msh(cfg.input_mesh), v.read_native_msh(shape['msh']), field)
    mapped = clone_hardware(reference)
    mapping = transform_structure(mapped, v.FromFrozenMap(field))
    hardware = protected_geometry(reference, mapped)
    check_model(mapped, roles)
    mapped.uncross_reference()
    print('[结构包容] %d' % shape['id'], flush=True)
    containment, _, _ = v.containment(mapped, cfg, roles, {}, margins)
    require(containment['status'] == 'PASS' and containment['wing_tail_rudder_failed_samples'] == 0, '变构包容未通过')
    properties = mass_moments(mapped, masses)
    assign_reference_mass(mapped, masses)
    print('[质量写卡] %d' % shape['id'], flush=True)
    checked = write_conserved_input(mapped, target/'structure.bdf', masses)
    require(checked['maximum_element_mass_relative_error'] <= 1e-10, '参考逐单元质量回读超差')
    I = np.asarray(properties['inertia_cg_kg_m2'])
    state = dict(status='PASS', shape_id=shape['id'], mass_kg=properties['mass_kg'], cg_m=properties['cg_m'],
        inertia_cg_components_kg_m2=[float(I[0, 0]), float(I[1, 1]), float(I[2, 2]),
                                    -float(I[0, 1]), -float(I[0, 2]), -float(I[1, 2])],
        morph_parameters={k: shape['values']['L_'+k] for k in PARAMETERS},
        surface=surface, mapping=mapping, hardware=hardware, containment=containment,
        reference_element_mass_max_relative_error=checked['maximum_element_mass_relative_error'],
        source_bdf=str(REFERENCE/'Zero/structure/structure.bdf'), nsm_id=19103)
    save(state_path, state)
    (analysis/'文件说明.txt').write_text('mass_properties.json：锁定参考单元质量kg、BASIC质心m、质心惯量张量kg m2、表面复现、内部结构包容及NSM19103回读。\n', encoding='utf-8')
    return state


def mass(ids, workers):
    # Windows spawn 的结构worker独立初始化，只复用只读来源。
    with ProcessPoolExecutor(max_workers=workers, initializer=local_modules) as pool:
        futures = {pool.submit(prepare_mass_one, s): s for s in shapes() if s['id'] in ids}
        for future in as_completed(futures):
            v = future.result()
            print('[锁定结构] %d %.9f kg' % (v['shape_id'], v['mass_kg']), flush=True)
    rows = []
    for s in shapes():
        if s['id'] and not (s['folder']/'structure/results_analysis/mass_properties.json').exists():
            continue
        v = mass_state(s)
        rows.append(dict(shape_id=s['id'], **dict(zip(p.base.BODY_COLUMNS, s['parameters'])),
            **{k: samples()[s['id']][k] for k in PARAMETERS},
            **{k: v[k] for k in ('bare_mass_kg', 'nonstructural_mass_kg', 'total_mass_kg')},
            **dict(zip(('cg_x_m', 'cg_y_m', 'cg_z_m'), v['cg_basic_m'])),
            **dict(zip(('Ixx_kg_m2', 'Iyy_kg_m2', 'Izz_kg_m2', 'Ixy_kg_m2', 'Ixz_kg_m2', 'Iyz_kg_m2'), v['inertia_cg_kg_m2']))))
    p.write_csv(ROOT/'results_analysis/structure_mass_properties.csv', rows)


def solve(root, ids, workers):
    entries = [e for e in read(root/'projects_manifest.json') if e['shape_id'] in ids]
    require(entries, '没有待运行项目')
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(p.solve_project, str(root), e, 3600.): e for e in entries}
        for future in as_completed(futures):
            records.append(future.result())
            print('[%s %d/%d] %s' % (root.name, len(records), len(entries), futures[future]['project']), flush=True)
    save(root/'results_analysis/analysis_summary.json', dict(status='OUTPUT_CHECKS_PASSED', projects=records))


def fastpanel(ids, workers):
    old = read(ROOT/'FastPanel/projects_manifest.json') if (ROOT/'FastPanel/projects_manifest.json').exists() else []
    entries = p.prepare_fastpanel(only_shape_ids=ids)
    combined = {e['shape_id']: e for e in old+entries}
    save(ROOT/'FastPanel/projects_manifest.json', list(combined.values()))
    solve(ROOT/'FastPanel', ids, workers)


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def coefficients():
    for entry in read(ROOT/'FastPanel/projects_manifest.json'):
        path = ROOT/'FastPanel'/entry['project']
        refs, axes = p.native.read_control(path)
        values = p.fp.native_values(dict(input=path, mesh=path.with_suffix('.msh'), references=refs, axes=axes))
        require(all(math.isfinite(v[c]) and abs(v[c]) <= 10 for v in values for c in p.COEFFICIENTS),
                'FastPanel系数非有限或量级异常：'+str(path))
    finish = reuse.specialize(p.finish_coefficients, [('len(result)!=305', 'len(result)!=300'),
        ('应为305组模型系数', '应为300组新构型模型系数')])
    rows = finish()
    base = csv_rows(REFERENCE/'results_analysis/rt_knee_cbaero_model_coefficients.csv')
    schema = list(rows[0])
    for r in base:
        rows.append({k: 0 if k == 'shape_id' else float(r[k]) for k in schema})
    for r in rows:
        r.update({k: samples()[int(r['shape_id'])][k] for k in PARAMETERS})
    rows.sort(key=lambda r: (int(r['shape_id']), float(r['mach'])))
    require(len(rows) == 305 and len(schema) == 101, '系数表规模/原101列接口不符')
    p.write_csv(ROOT/'results_analysis/rt_morph_61_cbaero_model_coefficients.csv', rows)
    save(ROOT/'results_analysis/model_coefficients.json', rows)
    temporary = ROOT/'results_analysis/rt_base_61_cbaero_model_coefficients.csv'
    temporary.unlink()
    return rows


def prepare_fluent():
    cases, geometries = package.build_plan(p.load_points())
    points = samples()
    for c in cases:
        c.update({k: points[c['geometry_id']][k] for k in PARAMETERS})
    FLUENT.mkdir(parents=True, exist_ok=True)
    p.ensure(FLUENT/'cases_manifest.json', p.base.json_bytes(dict(mesh_unit='mm', coefficient_frame='FRD', cases=cases)))
    split_path = FLUENT/'node_split_manifest.json'
    split = read(split_path) if split_path.exists() else split_manifest(cases)
    p.ensure(split_path, p.base.json_bytes(validate_split(cases, split)))
    p.ensure(FLUENT/'run_fluent_batch.py', package.portable_runner().encode('utf-8'))
    p.ensure(FLUENT/'fluent_case.jou.in', (HERE/'ma37b_fluent_multimach.jou.in').read_bytes())
    for name in ('watch_and_launch_fluent.py', 'run_ma37b_rt_node_worker.py'):
        p.ensure(FLUENT/name, (HERE/name).read_bytes())
    save(FLUENT/'geometry_manifest.json', geometries)
    mesh_prepare = reuse.specialize(package.prepare_meshes, [('[Pointwise %d/64]', '[Pointwise %d/60]')])
    mesh_prepare(geometries)
    spec = importlib.util.spec_from_file_location('morph_runner', FLUENT/'run_fluent_batch.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    settings = dict(iterations=3000, min_iterations=800, window=200, tol=1e-4, check_every=50, tui_version='24.1')
    template = (FLUENT/'fluent_case.jou.in').read_text(encoding='utf-8')
    for c in cases:
        work = runner.mesh_path(c).parent/'prepared_journals'
        work.mkdir(exist_ok=True)
        journal = runner.make_journal(c, settings, template, gui='off')
        journal = journal.replace('/file/read-case "input_mesh.cas"', '/file/read-case "../'+runner.mesh_path(c).name+'"')
        p.ensure(work/(runner.flight_tag(c)+'_'+c['state']+'.jou'), journal.encode('utf-8'))
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(FLUENT/'run_fluent_batch.py'), '--all-mach', '--check'], check=True)
    p.write_csv(FLUENT/'results_analysis/fluent_conditions.csv', cases)
    save(FLUENT/'results_analysis/package_summary.json', dict(status='LOCAL_INPUTS_CHECKED', new_cases=450, new_meshes=60,
        journals=450, surface_facet_tolerance_mm=1e-4, wall_zones=12, positive_minimum_cell_volume=True))


def user_env(name):
    value = None
    if sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
            try:
                value = winreg.QueryValueEx(key, name)[0]
            except FileNotFoundError:
                pass
    return value


def connection(node, secret):
    require(node in NODES, '本轮仅允许3389/6001/6002')
    host = user_env('MA37B_HOST_'+node) or user_env('MA37B_NODE_HOST')
    user = user_env('MA37B_USER_'+node) or user_env('MA37B_SSH_USER')
    port = int(user_env('MA37B_PORT_'+node) or node)
    require(host and user and secret, '远端连接环境变量缺失')
    return open_ssh_client({'host': host, 'port': port, 'username': user},
                           password=secret, host_key_policy='auto', timeout=30, keepalive=0)


def remote_python(client, code):
    return reuse.deploy.execute(client, "python3 - <<'MA37B_PY'\n"+code+"\nMA37B_PY")


def sha(path):
    return reuse.sha(path)


def remote_status(client, node):
    code = """import json,pathlib,subprocess,time
r=pathlib.Path(%r)
states={p.name:json.loads(p.read_text()) for p in (r/'results_analysis').glob('*.json') if p.name.startswith(('worker_','watchdog_','handoff_','core_resize_'))}
ps=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],universal_newlines=True).splitlines()[1:]
records=[(s.split(None,3),s) for s in ps if len(s.split(None,3))==4]
pids={int(v[0]) for v,s in records if str(r) in v[3] and 'python3 -' not in v[3]}
for v,s in records:
 if 'watch_and_launch_fluent.py' in v[3] or 'run_ma37b_rt_node_worker.py' in v[3] or 'queue_handoff(' in v[3] or 'core_handoff(' in v[3]:
  try:
   if pathlib.Path('/proc/'+v[0]+'/cwd').resolve()==r:pids.add(int(v[0]))
  except OSError:pass
for _ in range(12):
 more={int(v[0]) for v,s in records if int(v[1]) in pids}
 if more<=pids:break
 pids.update(more)
processes=[s for v,s in records if int(v[0]) in pids]
running_fluent=[s for v,s in records if int(v[0]) in pids and ('/fluent' in v[3] or '/fl_mpi' in v[3])]
print(json.dumps(dict(node=%r,sampled_utc=time.strftime('%%Y-%%m-%%dT%%H:%%M:%%SZ',time.gmtime()),states=states,processes=processes,fluent_processes=running_fluent)))
""" % (node_remote_root(node), node)
    value = json.loads(remote_python(client, code))
    save(FLUENT/'results_analysis'/('server_status_'+node+'.json'), value)
    return value


def deploy_node(client, node, plan):
    cfg = dict(NODES[node])
    remote_root = cfg['remote_root']
    if plan['spec'].get('workers'):
        cfg.update(nproc=max(w['nproc'] for w in plan['spec']['workers']),
                   reserve_cores=plan['spec'].get('reserve_cores', cfg['reserve_cores']))
    probe = """import sys,os,json,pathlib,shutil
r=pathlib.Path(%r); parent=r.parent
print(json.dumps(dict(python=list(sys.version_info[:3]),cores=os.cpu_count(),disk_free=shutil.disk_usage(str(parent)).free,
 fluent_executable=os.access(%r,os.X_OK),existing=[p.name for p in r.iterdir()] if r.exists() else [])))
""" % (remote_root, cfg['fluent_bin'])
    env = json.loads(remote_python(client, probe))
    require(env['python'] >= [3, 8] and env['fluent_executable'], '远端Python/Fluent路径不符')
    require(env['cores'] >= cfg['nproc']+cfg['reserve_cores'], '远端总核数不足以保留空闲核')
    local_bytes = sum((FLUENT/f).stat().st_size for f in plan['files'])
    require(env['disk_free'] > local_bytes*2+10*1024**3, '远端磁盘不足')
    manifest = p.base.json_bytes(plan['manifest'])
    with client.open_sftp() as sftp:
        if env['existing']:
            with sftp.open(remote_root+'/cases_manifest.json', 'rb') as stream:
                require(stream.read() == manifest, '目标目录非空且不属于本批输入，停止上传')
        reuse.deploy.mkdirs(sftp, remote_root)
        with sftp.open(remote_root+'/cases_manifest.json', 'wb') as stream:
            stream.write(manifest)
        for i, relative in enumerate(plan['files'], 1):
            local = FLUENT/relative
            target = remote_root+'/'+relative
            reuse.deploy.mkdirs(sftp, str(Path(target).parent).replace('\\', '/'))
            # 重传前比较输入；已启动目录的输入不覆盖。
            exists = False
            try:
                stat = sftp.stat(target)
                exists = stat.st_size == local.stat().st_size
            except OSError:
                pass
            if not exists:
                sftp.put(str(local), target)
            print('[上传 %s %d/%d] %s' % (node, i, len(plan['files']), relative), flush=True)
    hashes = {f: sha(FLUENT/f) for f in plan['files']}
    check = """import hashlib,json,pathlib
r=pathlib.Path(%r); expected=%r
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
bad=[s for s,h in expected.items() if digest(r/s)!=h]
assert not bad,bad
actual=sum(p.is_file() for p in r.rglob('*'))
print(json.dumps(dict(files=len(expected),remote_files=actual,sha256='PASS')))
""" % (remote_root, hashes)
    checked = json.loads(remote_python(client, check))
    log = reuse.deploy.execute(client, 'cd '+shlex.quote(remote_root)+' && python3 -B run_fluent_batch.py --all-mach --check')
    (FLUENT/'results_analysis'/('remote_check_'+node+'.log')).write_text(log, encoding='utf-8')
    launch = """import subprocess,pathlib,json,os
r=pathlib.Path(%r);env=os.environ.copy();env.pop('MA37B_SSH_PASSWORD',None)
(r/'results_analysis').mkdir(exist_ok=True)
with (r/'results_analysis'/%r).open('ab') as log:
 p=subprocess.Popen(['nohup','python3','-u',str(r/'watch_and_launch_fluent.py'),'--node',%r,'--reserve-cores',%r],
  cwd=str(r),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
print(json.dumps(dict(pid=p.pid,nohup=True)))
""" % (remote_root, 'watchdog_'+node+'.log', node, str(cfg['reserve_cores']))
    launched = json.loads(remote_python(client, launch))
    return dict(node=node, environment=env, upload=checked, expected_cases=plan['spec']['cases'],
                watchdog=launched, status='WATCHDOG_ARMED', reserve_cores=cfg['reserve_cores'], nproc=cfg['nproc'])


def remote_action(stage, nodes, secret):
    if stage == 'fluent-deploy':
        planner = reuse.specialize(reuse.deploy.deployment_plan, [('len(meshes)!=64', 'len(meshes)!=60')])
        plans = planner(FLUENT)
    results = []
    for node in nodes:
        client = connection(node, secret)
        try:
            if stage == 'fluent-deploy':
                results.append(deploy_node(client, node, plans[node]))
            elif stage == 'fluent-status':
                results.append(remote_status(client, node))
            else:
                remote_extract(client, node)
                target = FLUENT/'results_analysis'/('node_'+node)
                target.mkdir(exist_ok=True)
                remote_root = node_remote_root(node)
                with client.open_sftp() as sftp:
                    for name in sftp.listdir(remote_root+'/results_analysis'):
                        if name.endswith(('.csv', '.json')):
                            sftp.get(remote_root+'/results_analysis/'+name, str(target/name))
                results.append(dict(node=node, status='EXTRACTED'))
        finally:
            client.close()
    if stage == 'fluent-deploy':
        path = FLUENT/'results_analysis/server_launch_summary.json'
        previous = read(path).get('nodes', []) if path.exists() else []
        merged = {v['node']: v for v in previous}
        for v in results:
            merged[v['node']] = dict(merged.get(v['node'], {}), **v)
        summary = dict(status='WATCHDOGS_ARMED', nodes=[merged[n] for n in NODES if n in merged])
        save(path, summary)
        save(FLUENT/'results_analysis/analysis_summary.json', summary)
    elif stage == 'fluent-extract':
        save(FLUENT/'results_analysis/analysis_summary.json', dict(status='FLUENT_RUNNING_RESULTS_EXTRACTED', nodes=results))
    return results


def remote_extract(client, node):
    # 迁出清单保留供旧worker完成重试，系数汇总仅导出当前责任队列。
    code = """import os,sys,json,pathlib,fcntl
r=pathlib.Path(%r);os.chdir(str(r));sys.path.insert(0,str(r))
import run_fluent_batch as batch
with (r/batch.MANIFEST).open(encoding='utf-8') as stream:
 fcntl.flock(stream.fileno(),fcntl.LOCK_SH)
 source=json.load(stream)
 spec=json.loads((r/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][%r]
 ids={cid for worker in spec['workers'] for cid in worker['case_ids']}
 cases=[case for case in source['cases'] if case['case_id'] in ids]
 assert len(cases)==len(ids)==spec['cases'],'责任清单不完整'
 groups={}
 for case in cases:groups.setdefault((case['geometry_id'],case['mach']),set()).add(case['state'])
 assert all(states==set(batch.REQUIRED_STATES) for states in groups.values()),'六状态组不完整'
 batch.export_results(cases,ids,0.)
print(json.dumps(dict(node=%r,cases=len(cases),status='EXTRACTED')))
""" % (node_remote_root(node), node, node)
    return json.loads(remote_python(client, code).splitlines()[-1])


def merge_fluent():
    validate_split(read(FLUENT/'cases_manifest.json')['cases'], read(FLUENT/'node_split_manifest.json'))
    # 复用逐工况载荷/系数/差分检查；适配三节点与450例新增规模。
    merge = reuse.specialize(reuse.deploy.merge_node_results, [("('6002','6001','3389')", "tuple(split)"),
        ('480', '450'), ('16构型', '15构型'), ('64份', '60份'), ('80行', '75行')])
    summary = merge(FLUENT)
    prefix = FLUENT.name+'_'+reuse.SCOPE
    native_prefix = NATIVE.name+'_'+reuse.SCOPE
    for suffix, count in (('_coefficients.csv', 480), ('_model_coefficients.csv', 80)):
        path = FLUENT/'results_analysis'/(prefix+suffix)
        rows = csv_rows(path)
        base = csv_rows(NATIVE/'results_analysis'/(native_prefix+suffix))
        for r in base:
            r['geometry_id'] = '0'
            if 'case_id' in r:
                r['case_id'] = r['case_id'].replace('Fluent_61_', 'Fluent_0_')
            r['sample_use'] = '拟合'
            r['source_reuse'] = str(NATIVE)
        for r in rows:
            r['source_reuse'] = ''
        rows += base
        for r in rows:
            r.update({k: samples()[int(r['geometry_id'])][k] for k in PARAMETERS})
        rows.sort(key=lambda r: (float(r['mach']), r['sample_use'] != '拟合', int(r['geometry_id'])))
        require(len(rows) == count, 'Fluent全集规模不符')
        if suffix == '_coefficients.csv':
            for index, r in enumerate(rows, 1):
                r['index'] = index
            require(len({r['case_id'] for r in rows}) == 480, 'Fluent全集工况重复')
            summary.update(cases=480, counts=dict(Counter(r['status'] for r in rows)))
        else:
            summary.update(complete_six_state_sets=sum(str(r.get('complete_six_states')).lower() == 'true' for r in rows),
                           strict_same_fmg_sets=sum(str(r.get('strict_same_fmg_init')).lower() == 'true' for r in rows))
        p.write_csv(path, rows)
    summary.update(new_cases=450, reused_cases=30, total_cases=480, model_groups=80)
    from run_ma37b_ma4_beta_stability import apply_adopted_results
    summary = apply_adopted_results(FLUENT, summary)
    save(FLUENT/'results_analysis'/('fluent_'+reuse.SCOPE+'_summary.json'), summary)
    save(FLUENT/'results_analysis/analysis_summary.json', summary)
    return summary


def descriptions():
    for root in (ROOT, FLUENT):
        root.mkdir(parents=True, exist_ok=True)
        analysis = root/'results_analysis'
        analysis.mkdir(exist_ok=True)
        dirs = [p.name for p in root.iterdir() if p.is_dir()]
        text = ('最终采用任务：新版12区61构型变构；冻结基准：'+str(FREEZE)+'。\n'
            '入口：DOE_Calcu_process/run_ma37b_rt_morph_doe_61.py；--run执行，省略仅检查。\n'
            'M00_ref：只读复用Knee结构、CBAERO、FastPanel和30例已收敛Fluent，不改写来源。\n'
            '新构型1..60：SF[-40,40]deg、TW[-15,15]deg、HL[0,2500]mm；LHS60，seed42；尾翼固定。\n'
            '裸结构参考质量31665.30723232659kg；非结构4000kg，BASIC[8.55,0,0]m；NSM19103守恒。\n'
            'Zero/Delta/FastPanel：各构型裸质心为矩心，总质量求五马赫参考攻角。\n'
            'Fluent：15个新构型60份10mm T-Rex 12壁面网格，450例；min800/max3000/window200/tol1e-4/check50。\n'
            '节点设置：3389为3x72核/reserve16，6001为1x56核/reserve8，6002为1x68核/reserve4；实际队列以node_split_manifest.json为准。\n'
            '顺序：Fluent15几何/锁定质量/Zero/参考攻角/网格/部署启动，然后rest45及全部Delta/FastPanel/系数。\n'
            '实际一级目录：'+', '.join(dirs)+'。\n报告与状态：results_analysis；具体已完成项以analysis_summary.json及各阶段摘要为准。\n')
        (root/'任务说明.txt').write_text(text, encoding='utf-8')
        lines = []
        if root == ROOT:
            lines += ['来源引用：Knee/Zero/structure/structure.bdf -> 新构型structure/structure.bdf；仅继承材料、拓扑与参考单元质量，重新计算质心与惯量。',
                      '来源引用：Knee原生CBAERO/FastPanel -> 系数表shape_id=0；30例Knee Fluent -> 后续fluent-merge零号，来源目录保持只读。']
            for row in samples()[1:]:
                folder = ROOT/(ROOT.name+'_'+str(row['id']))
                if not folder.is_dir():
                    continue
                state = folder/'structure/results_analysis/mass_properties.json'
                status = read(state)['status'] if state.exists() else '结构待完成'
                lines.append(folder.name+'：Zero表面/锁定结构/五马赫CBAERO；参数'+str({k: row[k] for k in PARAMETERS})+'；结构状态'+status+'。')
            lines += ['Delta：对应构型四种舵偏表面和20项CBAERO，依赖Zero精确参考攻角。',
                      'FastPanel：对应构型Ma0.6侧滑0/+5deg项目，仅采用侧力、滚转、偏航增量。',
                      'Sculptor_source：本任务隔离的原始12区工作副本；CBAERO_template：相同14810面元的原生设置输入。']
        else:
            fit, valid = select_fluent()
            for sid in fit+valid:
                name = ROOT.name+'_'+str(sid)
                if (FLUENT/name).is_dir():
                    lines.append(name+'：Zero/De_p15/Da_p10/Dr_p15四份外场网格，各prepared_journals保存五马赫六状态所需Journal；新算30例，属于'+('拟合' if sid in fit else '独立验证')+'。')
            lines += ['results_analysis/node_3389、node_6001、node_6002：fluent-extract实际回传的无流场CSV/JSON；提取前待生成。',
                      'node_split_manifest.json：三节点实际队列；以完整构型/Ma六状态组分配至单worker，450例零重复零遗漏。']
            split_path = FLUENT/'node_split_manifest.json'
            if split_path.exists():
                for node, spec in read(split_path)['nodes'].items():
                    lines.append('节点%s：%d例，%d份网格，worker队列%s，实际核数%s。' %
                                 (node, spec['cases'], len(spec['meshes']), [len(w['case_ids']) for w in spec['workers']],
                                  [w['nproc'] for w in spec['workers']]))
                    if spec.get('license_server'):
                        lines.append('节点%s使用浮动许可证%s，依赖对应许可证服务与节点间网络。' % (node, spec['license_server']))
        with (root/'任务说明.txt').open('a', encoding='utf-8') as stream:
            stream.write('\n'.join(lines)+'\n')
        meanings = {'structure_mass_properties.csv': '已验收构型裸质量/总质量kg、BASIC质心m、惯性积kg m2与三项变构参数。',
            'rt_morph_61_cbaero_model_coefficients.csv': '61构型五马赫305行；原101列接口加三项变构参数共104列，导数每rad。',
            'reference_points.json': '各构型五马赫精确参考攻角deg、动压Pa、裸质心m与总质量kg。',
            'reference_points.csv': '同reference_points.json的表格形式。',
            'model_coefficients.json': '同模型系数表的数据。',
            'analysis_summary.json': '本次阶段状态、实际项目数、必要校验或简短失败原因。',
            'geometry_summary.json': '已生成表面数量、7407节点/14810三角面与本批核验构型。',
            'mesh_summary.json': '逐份12壁面外场网格的正最小体积mm3、面片检查与Pointwise警告数。',
            'package_summary.json': '450例/60网格/450Journal的本地输入核验。',
            'fluent_conditions.csv': '450例新增工况、参考状态、矩心与三项变构参数。',
            'mass_properties.json': '本构型参考质量kg、质心m、惯性积kg m2、包容和NSM19103回读。',
            'coefficient_use_summary.json': 'FastPanel仅采用侧向侧滑增量的范围与原生诊断。'}
        for folder in root.rglob('results_analysis'):
            actual = [f.name+'：'+meanings.get(f.name, '本任务原生检查、状态或提取结果；用途见文件名及任务说明。')
                      for f in sorted(folder.iterdir()) if f.is_file() and f.name != '文件说明.txt']
            (folder/'文件说明.txt').write_text('\n'.join(actual)+'\n', encoding='utf-8')


def check_local():
    rows = csv_rows(ROOT/'results_analysis/rt_morph_61_cbaero_model_coefficients.csv')
    masses = csv_rows(ROOT/'results_analysis/structure_mass_properties.csv')
    require(len(rows) == 305 and len(masses) == 61 and len(rows[0]) == 104, '本地数据库规模不符')
    require({(int(r['shape_id']), float(r['mach'])) for r in rows} == {(i, ma) for i in range(61) for ma, _, _ in reuse.FLIGHTS}, '构型/工况重复或遗漏')
    for r in rows+masses:
        require(all(v != '' and math.isfinite(float(v)) for v in r.values()), '数据库空值或非有限值')
        require(abs(float(r['bare_mass_kg'])-frozen()['native_structure']['bare_mass_kg']) < 1e-6, '数据库质量不守恒')
    for sid in range(1, 61):
        state = read(ROOT/(ROOT.name+'_'+str(sid))/'structure/results_analysis/mass_properties.json')
        require(state['status'] == 'PASS' and state['containment']['wing_tail_rudder_failed_samples'] == 0, '包容未全部通过')
    counts = {}
    for root, expected, key in ((ROOT, 300, 'new_zero_projects'), (ROOT/'Delta', 1200, 'new_delta_projects'),
                                (ROOT/'FastPanel', 60, 'new_fastpanel_projects')):
        entries = read(root/'projects_manifest.json')
        require(len(entries) == len({e['project'] for e in entries}) == expected, '原生项目计数或唯一性不符：'+str(root))
        require(all(read((root/e['project']).with_suffix('.completion.json'))['state'] == 'OUTPUT_CHECKS_PASSED'
                    for e in entries), '原生项目存在未验收状态')
        counts[key] = len(entries)
    lift_residual = max(abs(float(r['lift_balance_residual_N'])) for r in rows)
    require(lift_residual <= 1e-5, '参考攻角升力平衡超差')
    summary = dict(status='LOCAL_DATABASE_PASSED', shapes=61, coefficient_rows=305, columns=104,
                   **counts, maximum_lift_balance_residual_N=lift_residual,
                   wing_tail_rudder_failed_samples=0, frozen_reference_reused=True)
    save(ROOT/'results_analysis/analysis_summary.json', summary)
    return summary


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=STAGES)
    cli.add_argument('--subset', choices=('fluent15', 'rest45', 'all60'), default='all60')
    cli.add_argument('--cbaero-workers', type=int, choices=range(1, 17), default=8, metavar='1..16')
    cli.add_argument('--structure-workers', type=int, choices=range(1, 17), default=4, metavar='1..16')
    cli.add_argument('--nodes', nargs='+', choices=tuple(NODES), default=list(NODES))
    cli.add_argument('--run', action='store_true')
    return cli


def main(argv=None):
    os.environ.pop('MA37B_SSH_PASSWORD', None)
    cli = parser()
    args = cli.parse_args(argv)
    if len(set(args.nodes)) != len(args.nodes):
        cli.error('--nodes不可重复')
    frozen()
    ids = selected_ids(args.subset)
    fit, validation = select_fluent()
    plan = dict(stage=args.stage, subset=args.subset, ids=ids, fluent_fit=[0]+fit,
                fluent_validation=validation, nodes=NODES, external_operations=False)
    if not args.run:
        print(json.dumps(plan, ensure_ascii=False))
        return 0
    local_modules()
    with isolated():
        if args.stage in ('fluent-deploy', 'fluent-status', 'fluent-extract'):
            secret = user_env('MA37B_SSH_PASSWORD')
            result = remote_action(args.stage, args.nodes, secret)
        elif args.stage == 'plan':
            save(ROOT/'design_metadata.json', dict(plan, samples=samples(), bounds=BOUNDS, seed=42,
                freeze=str(FREEZE), reference=str(REFERENCE)))
            result = plan
        elif args.stage == 'geometry':
            result = geometry(ids)
        elif args.stage == 'mass':
            result = mass(ids, args.structure_workers)
        elif args.stage in ('zero', 'delta'):
            root = ROOT if args.stage == 'zero' else ROOT/'Delta'
            p.prepare_cbaero(args.stage == 'delta', only_shape_ids=ids)
            result = solve(root, ids, args.cbaero_workers)
        elif args.stage == 'reference':
            result = p.extract_zero(only_shape_ids=ids)
        elif args.stage == 'fastpanel':
            result = fastpanel(ids, args.cbaero_workers)
        else:
            result = {'coefficients': coefficients, 'fluent-prepare': prepare_fluent,
                      'fluent-merge': merge_fluent, 'check': check_local}[args.stage]()
    descriptions()
    print(json.dumps(dict(stage=args.stage, status='COMPLETED', result=result if args.stage in ('check', 'fluent-deploy', 'fluent-status') else None), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        if '--run' in sys.argv and len(sys.argv)>1 and sys.argv[1] in STAGES:
            target = FLUENT if sys.argv[1].startswith('fluent-') else ROOT
            save(target/'results_analysis/analysis_summary.json', dict(status='FAILED', stage=sys.argv[1], error=str(error)))
        raise
