"""第三章采用变构策略的隔离原生回代；--run 才执行求解、部署或收集。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import csv
import importlib.util
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import run_ma37b_rt_knee_backsubstitution as base
import run_ma37b_rt_morph_doe_61 as doe
from Nastran.rt_common.cluster import get_node_spec, open_ssh_client

PROJECT = HERE.parent
ROOT = doe.DATA/'MA37B_RT_Morph_Knee_Backsub_Validation'
FLUENT = doe.DATA/'MA37B_RT_Morph_Knee_Backsub_Fluent_60cases'
OUTPUT = PROJECT/'output/MA37B_RT_Morph_Knee_backsubstitution'
ANALYSIS = OUTPUT/'results_analysis'
MATLAB = Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe')
LIMIT_FIELDS = ['node', 'worker', 'worker_id', 'worker_process', 'case_id', 'geometry_id', 'mach', 'state',
                'iteration', 'status', 'max_scaled_residual', 'max_coefficient_range',
                'min_courant', 'max_courant', 'stop_reason', 'monitor_request_iteration']
_DEFAULT_REMOTE = get_node_spec('3389')['remote_roots']['fluent_morph_knee']
REMOTE = _DEFAULT_REMOTE
ADOPTED = PROJECT/'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_adopted_morph_strategies.json'
PARAMETERS = doe.PARAMETERS
FLIGHTS = base.FLIGHTS
NODES = {
    n: dict(fluent_bin=doe.NODES[n]['fluent_bin'], remote_root=get_node_spec(n)['remote_roots']['fluent_morph_knee'])
    for n in ('3389', '6001', '6002')
}
NODES['6002']['license_server'] = doe.NODES['6002']['license_server']


def node_remote_root(node):
    if REMOTE != _DEFAULT_REMOTE:
        return REMOTE
    return NODES[str(node)]['remote_root']
ASSIGNMENT = {'3389': [(64, ((1, .6), (1, 4.), (1, 12.))),
                       (64, ((1, 1.4), (3, 1.4), (1, 8.)))],
              '6001': [(44, ((2, .6), (4, 4.)))],
              '6002': [(36, ((5, 8.), (6, 12.)))]}
read, save, require = base.read, base.save, base.require
csv_rows = doe.csv_rows


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def adopted():
    frozen = doe.frozen()
    value = read(ADOPTED)
    for key in ('x_g_star_mm', 'x_s0_mm', 'x_w_R_star', 'reference_ld'):
        require(value['frozen_baseline'][key] == frozen[key], '采用策略的冻结硬件不一致：'+key)
    strategies = value['strategies']
    rows = []
    for key in ('P_F_R_star_knee', 'P_M_R_star_knee'):
        points = strategies[key]['per_mach']
        require([r['Mach'] for r in points] == [f[0] for f in FLIGHTS], '采用策略五工况不完整')
        for k, point in enumerate(points):
            require(len(point['weights']) == 8 and all(math.isfinite(v) and v > 0 for v in point['weights']), '8维权重无效')
            require(all(lo <= point['x_m'][p] <= hi for p, (lo, hi) in zip(PARAMETERS, doe.BOUNDS)), '变构参数越界')
            rows.append(dict(geometry_id=1 if key.startswith('P_F') else k+2,
                             strategy_key=key, **point))
    require(all(r['x_m'] == rows[0]['x_m'] for r in rows[:5]), '固定策略外形不唯一')
    require(len({tuple(r['x_m'][p] for p in PARAMETERS) for r in rows}) == 6, '采用外形应为6个')
    return value, rows


class Shapes(list):
    def __getitem__(self, index):
        if isinstance(index, int):
            return next(s for s in self if s['id'] == (1 if index == 0 else index))
        return super().__getitem__(index)


def shapes(delta=False):
    _, points = adopted()
    body = doe.frozen()['x_g_star_mm']
    names = re.findall(r'(?m)^\t([A-Za-z_]\w*)\s*$', p.base.read_text(p.base.only_file(p.SOURCE, '.vol')))
    result = Shapes()
    for sid in range(1, 7):
        row = next(v for v in points if v['geometry_id'] == sid)
        for variant, de, da, dr in (p.VARIANTS if delta else (('Zero', 0., 0., 0.),)):
            name = ROOT.name+'_'+str(sid)
            folder = ROOT/'Delta'/name/variant if delta else ROOT/name
            if delta:
                name += '_'+variant
            values = dict.fromkeys(names, 0.)
            values.update(body)
            for key in PARAMETERS:
                for side in ('L_', 'R_'):
                    require(side+key in values, '12区变构控制组缺失')
                    values[side+key] = row['x_m'][key]
            values.update(Elev_deg=de, L_aileron_deg=da, R_aileron_deg=-da,
                          L_rudder_deg=dr, R_rudder_deg=dr)
            require(set(values) == set(names), '12区控制组不完整')
            result.append(dict(id=sid, name=name, folder=folder, variant=variant,
                parameters=tuple(body[k] for k in p.base.BODY_COLUMNS), values=values,
                msh=folder/(name+'.msh'), cas=folder/(name+'.cas'), delta_e=de, delta_a=da, delta_r=dr))
    return result


def mass_state(shape):
    s = next(s for s in shapes() if s['id'] == shape['id'])
    v = read(s['folder']/'structure/results_analysis/mass_properties.json')
    require(v['status'] == 'PASS' and abs(v['mass_kg']-31665.30723232659) < 1e-8, '结构质量未通过')
    return dict(bare_mass_kg=v['mass_kg'], nonstructural_mass_kg=4000., total_mass_kg=v['mass_kg']+4000.,
                cg_basic_m=v['cg_m'], inertia_cg_kg_m2=v['inertia_cg_components_kg_m2'])


def split_manifest(cases):
    require(len(cases) == len({c['case_id'] for c in cases}) == 60, '须有60个独立工况')
    groups = {}
    for c in cases:
        groups.setdefault((c['geometry_id'], c['mach']), []).append(c)
    expected = {g for workers in ASSIGNMENT.values() for _, pairs in workers for g in pairs}
    require(set(groups) == expected and all({c['state'] for c in g} ==
            {'REF', 'ALPHA_p5', 'BETA_p5', 'DE_p15', 'DA_p10', 'DR_p15'} and len(g) == 6
            for g in groups.values()), '10个六状态组不完整')
    nodes = {}
    assigned = []
    for node, workers in ASSIGNMENT.items():
        queues = []
        for i, (cores, pairs) in enumerate(workers):
            ids = [c['case_id'] for pair in pairs for c in groups[pair]]
            queues.append(dict(worker=i, name='worker_'+node+'_'+chr(97+i), nproc=cores, case_ids=ids))
            assigned.extend(ids)
        selected = [c for c in cases if c['case_id'] in {v for q in queues for v in q['case_ids']}]
        nodes[node] = dict(**NODES[node], cases=len(selected), workers=queues,
            geometry_ids=sorted({c['geometry_id'] for c in selected}), meshes=sorted({c['mesh'] for c in selected}))
        require(len(nodes[node]['meshes']) == 8, '各节点应上传8份网格')
    require(len(assigned) == len(set(assigned)) == 60, '工况重复或遗漏')
    return dict(nodes=nodes)


@contextmanager
def isolated():
    global p, package
    doe.local_modules()
    p, package = doe.p, doe.package
    original = p.config
    original_flights = p.flight_cases
    original_plan = p.plan_projects
    original_fastpanel = p.prepare_fastpanel
    _, points = adopted()
    allowed = {(r['geometry_id'], r['Mach']) for r in points}
    def flight_cases(shape, point=None):
        return [r for r in original_flights(shape, point) if (shape['id'], r['mach']) in allowed]
    def plan_projects(surfaces, cases, template):
        short = [dict(s, name='G%d_%s' % (s['id'], s['variant']),
                      folder=ROOT/'Delta'/('G%d_%s' % (s['id'], s['variant'])))
                 if s['variant'] != 'Zero' else s for s in surfaces]
        return original_plan(short, {s['name']: cases[old['name']] for old, s in zip(surfaces, short)}, template)
    def prepare_fastpanel(only_shape_ids=None):
        adapted = base.specialize(original_fastpanel, [
            ("path=FAST/shape['name']/(shape['name']+'_FastPanel.cbaero')",
             "path=FAST/('G%d'%shape['id'])/('G%d_FastPanel.cbaero'%shape['id'])")])
        return adapted(only_shape_ids=only_shape_ids)
    changes = [(p, dict(ROOT=ROOT, DELTA=ROOT/'Delta', FAST=ROOT/'FastPanel', FLUENT=FLUENT,
        FIT=(), VALIDATION=tuple(range(1, 7)), shapes=shapes, mass_state=mass_state, flight_cases=flight_cases,
        plan_projects=plan_projects,
        prepare_fastpanel=prepare_fastpanel,
        config=lambda: dict(original(), root=str(ROOT), fixed_body=doe.frozen()['x_g_star_mm']))),
        (doe, dict(ROOT=ROOT, FLUENT=FLUENT, shapes=shapes)),
        (package, dict(build_plan=base.specialize(package.build_plan, [('len(cases)!=480', 'len(cases)!=60'),
            ('len(geometries)!=64', 'len(geometries)!=24'), ('480例/64网格', '60例/24网格')]),
            split_manifest=split_manifest))]
    old = [(module, {k: getattr(module, k) for k in updates}) for module, updates in changes]
    try:
        for module, updates in changes:
            for k, v in updates.items():
                setattr(module, k, v)
        yield
    finally:
        for module, values in reversed(old):
            for k, v in values.items():
                setattr(module, k, v)


def geometry():
    checkpoint = ANALYSIS/'geometry_validation.json'
    if checkpoint.is_file():
        checked = read(checkpoint)
        require(checked['status'] == 'PASS' and checked['surfaces'] == 30, '几何检查点无效')
        for s in [*shapes(), *shapes(True)]:
            require(s['cas'].is_file() and p.native.mesh_signature(s['msh'])[:2] == (7407, 14810), '已验证表面缺失或拓扑变化')
        print('[几何] 复用已验证的30份表面', flush=True)
        return
    p.prepare_template()
    for delta in (False, True):
        target = ROOT/'Delta' if delta else ROOT
        target.mkdir(parents=True, exist_ok=True)
        p.base.prepare_geometry(dict(p.config(), root=str(target)), shapes(delta), 600)
    surfaces = [*shapes(), *shapes(True)]
    require(len(surfaces) == 30, '应有30份Sculptor表面')
    for s in surfaces:
        require(p.native.mesh_signature(s['msh'])[:2] == (7407, 14810), '表面拓扑不符')
    save(ANALYSIS/'geometry_validation.json', dict(status='PASS', geometries=6, surfaces=30,
        nodes=7407, triangles=14810, wall_zones=list(p.WALLS)))


def prepare_mass(sid):
    with isolated():
        shape = shapes()[sid]
        return doe.prepare_mass_one(shape)


def structure_identity(source, target):
    from pyNastran.bdf.bdf import read_bdf
    a, b = [read_bdf(str(f), xref=False, validate=True, debug=False) for f in (source, target)]
    checks = dict(GRID=set(a.nodes) == set(b.nodes), EID=set(a.elements) == set(b.elements))
    checks['PID_connectivity'] = checks['EID'] and all((e.type, e.Pid(), e.node_ids) ==
        (b.elements[i].type, b.elements[i].Pid(), b.elements[i].node_ids) for i, e in a.elements.items())
    for name in ('properties', 'rigid_elements'):
        aa, bb = getattr(a, name), getattr(b, name)
        checks[name] = set(aa) == set(bb) and all(aa[k].raw_fields() == bb[k].raw_fields() for k in aa)
    checks['materials'] = set(a.materials) == set(b.materials)
    for mid, material in a.materials.items():
        actual = b.materials[mid]
        require(actual.rho == 0., '守恒NSM模型仍含材料密度质量')
        # 密度质量由NSM19103逐单元守恒表示；弹性材料常数逐项保持。
        actual.rho = material.rho
        checks['materials'] = checks['materials'] and actual.raw_fields() == material.raw_fields()
    checks['MPC'] = str(a.mpcs) == str(b.mpcs) and str(a.mpcadds) == str(b.mpcadds)
    require(all(checks.values()), '结构身份核验失败：'+str(checks))
    return dict(status='PASS', checks=checks, grids=len(a.nodes), elements=len(a.elements),
                properties=len(a.properties), materials=len(a.materials), rigid_elements=len(a.rigid_elements),
                mass_representation='REFERENCE_ELEMENT_NSM19103_PLUS_INTRINSIC_SECTION_INERTIA')


def mass():
    import numpy as np
    with ProcessPoolExecutor(max_workers=3) as pool:
        for v in pool.map(prepare_mass, range(1, 7)):
            print('[结构完成] G%d %.9f kg' % (v['shape_id'], v['mass_kg']), flush=True)
    rows, validations = [], []
    for s in shapes():
        v = doe.prepare_mass_one(s)
        identity = structure_identity(v['source_bdf'], s['folder']/'structure/structure.bdf')
        I = v['inertia_cg_components_kg_m2']
        tensor = np.array([[I[0], -I[3], -I[4]], [-I[3], I[1], -I[5]], [-I[4], -I[5], I[2]]])
        require(np.linalg.eigvalsh(tensor).min() > 0, '裸惯量非SPD')
        save(ANALYSIS/('G%d_structure_validation.json' % s['id']), dict(native=v, identity=identity,
            minimum_inertia_eigenvalue=float(np.linalg.eigvalsh(tensor).min())))
        validations.append(dict(geometry_id=s['id'], bare_mass_error_kg=v['mass_kg']-31665.30723232659,
            minimum_inertia_eigenvalue=float(np.linalg.eigvalsh(tensor).min()),
            full_containment_status=v['containment']['full_containment_status'],
            wing_tail_rudder_failed_samples=v['containment']['wing_tail_rudder_failed_samples'],
            inherited_fuselage_failed_samples=v['containment']['inherited_fuselage_failed_samples'],
            hardware_identity=identity['status'],
            maximum_element_mass_relative_error=v['reference_element_mass_max_relative_error']))
        state = mass_state(s)
        rows.append(dict(shape_id=s['id'], **dict(zip(p.base.BODY_COLUMNS, s['parameters'])),
            **{k: s['values']['L_'+k] for k in PARAMETERS},
            **{k: state[k] for k in ('bare_mass_kg', 'nonstructural_mass_kg', 'total_mass_kg')},
            **dict(zip(('cg_x_m', 'cg_y_m', 'cg_z_m'), state['cg_basic_m'])),
            **dict(zip(('Ixx_kg_m2', 'Iyy_kg_m2', 'Izz_kg_m2', 'Ixy_kg_m2', 'Ixz_kg_m2', 'Iyz_kg_m2'), I))))
    write_csv(ANALYSIS/'structure_mass_properties.csv', rows)
    write_csv(ANALYSIS/'structure_validation_summary.csv', validations)


def coefficients(workers):
    ids = list(range(1, 7))
    p.prepare_cbaero(False)
    doe.solve(ROOT, ids, workers)
    points = p.extract_zero()
    require(len(points) == 10, '参考攻角应有10个目标点')
    p.prepare_cbaero(True)
    doe.solve(ROOT/'Delta', ids, workers)
    p.prepare_fastpanel(only_shape_ids=[1, 2])
    doe.solve(ROOT/'FastPanel', [1, 2], workers)
    finish = base.specialize(p.finish_coefficients, [('len(result)!=305', 'len(result)!=10'),
        ('应为305组模型系数', '应为10组模型系数')])
    rows = finish()
    write_csv(ANALYSIS/'cbaero_model_coefficients.csv', rows)
    write_csv(ANALYSIS/'reference_points.csv', points)
    save(ANALYSIS/'cbaero_validation.json', dict(status='PASS', operating_pairs=10,
        finite_model_coefficients=True, maximum_lift_balance_residual_N=max(abs(r['lift_balance_residual_N']) for r in rows),
        fastpanel_use='CY_Cl_Cn_beta_increment_only_at_Ma0p6'))
    return rows


def prepare_package():
    package.prepare(True)
    save(FLUENT/'results_analysis/analysis_summary.json', dict(status='LOCAL_INPUTS_CHECKED',
        cases=60, meshes=24, pointwise_passed=24, prepared_journals=60, wall_zones=12, fluent_solver='NOT_RUN'))
    split = read(FLUENT/'node_split_manifest.json')
    save(ANALYSIS/'node_split_manifest.json', split)
    save(ANALYSIS/'pointwise_validation.json', read(FLUENT/'results_analysis/mesh_summary.json'))
    write_csv(ANALYSIS/'pointwise_mesh_summary.csv', [dict(r, wall_zones=';'.join(r['wall_zones']))
        for r in read(ANALYSIS/'pointwise_validation.json')['meshes']])
    return split


def matlab(command):
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    expression = "addpath('"+str(PROJECT/'matlab/rt_morph_backsub').replace('\\', '/')+"');"+command+';'
    subprocess.run([str(MATLAB), '-logfile', str(ANALYSIS/'matlab_backsub.log'), '-batch', expression],
                   cwd=ANALYSIS, check=True)


def connection(node):
    # 从HKCU用户环境读取；不回退到进程或系统环境。
    host, port, user, secret = [doe.user_env(n) for n in
        ('MA37B_HOST_'+node, 'MA37B_PORT_'+node, 'MA37B_USER_'+node, 'MA37B_SSH_PASSWORD')]
    require(all((host, port, user, secret)), 'Windows用户SSH环境变量缺失，节点'+node)
    return open_ssh_client({'host': host, 'port': int(port), 'username': user},
                           password=secret, host_key_policy='auto', timeout=30, keepalive=0)


def remote_python(client, code):
    return base.remote_python(client, code)


def iteration_limits(rows, split):
    owners = {cid: (node, w['name'], w['worker']) for node, spec in split['nodes'].items()
              for w in spec['workers'] for cid in w['case_ids']}
    result = []
    for r in rows:
        require(r['case_id'] in owners, '未知远端算例')
        if r['status'] == 'ITERATION_LIMIT_SAVED':
            node, worker, wid = owners[r['case_id']]
            record = dict.fromkeys(LIMIT_FIELDS, '')
            record.update({k: r[k] for k in LIMIT_FIELDS if k in r})
            record.update(node=node, worker=worker, worker_id=wid, worker_process='worker_%s_%d' % (node, wid))
            result.append(record)
    return sorted(result, key=lambda r: (r['node'], r['worker'], r['case_id']))


def remote_snapshot(client, node):
    code = r'''import json,pathlib,subprocess,os,re,time
r=pathlib.Path(%r); os.chdir(str(r)); import sys; sys.path.insert(0,str(r))
import run_fluent_batch as b
cases=b.read_json(r/b.MANIFEST)['cases']
rows=[dict(c,**{k:v for k,v in b.collect(c).items() if k!='case'}) for c in cases]
states={p.name:json.loads(p.read_text()) for p in (r/'results_analysis').glob('worker_*.json')}
ps=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],universal_newlines=True).splitlines()[1:]
records=[s.split(None,3) for s in ps if len(s.split(None,3))==4]
pids={int(v[0]) for v in records if str(r/'run_ma37b_rt_node_worker.py') in v[3] and ' -c ' not in v[3]}
for _ in range(16):
 more={int(v[0]) for v in records if int(v[1]) in pids}
 if more<=pids:break
 pids.update(more)
processes=[' '.join(v) for v in records if int(v[0]) in pids]
active=[]
for name,s in states.items():
 case=next((c for c in cases if c['case_id']==s.get('active_case_id')),None)
 info=dict(state_file=name,**s)
 worker_args='--worker '+str(s['worker'])
 roots={int(v[0]) for v in records if str(r/'run_ma37b_rt_node_worker.py') in v[3] and worker_args in v[3] and ' -c ' not in v[3]}
 tree=set(roots)
 for _ in range(16):
  more={int(v[0]) for v in records if int(v[1]) in tree}
  if more<=tree:break
  tree.update(more)
 info['alive']=bool(roots)
 info['fluent_processes']=[' '.join(v) for v in records if int(v[0]) in tree and '/fluent' in v[3]]
 info['observed_thread_counts']=sorted({int(v) for line in info['fluent_processes'] for v in re.findall(r'(?:^| )-t(\d+)(?: |$)',line)})
 if case:
  work=b.case_directory(case)
  info['case_directory']=str(work)
  logs=list(work.glob('*.log'))+list(work.glob('*.trn'))+list(work.glob('*.out'))
  iterations=[]; errors=[]
  for path in logs:
   with path.open('rb') as f:
    f.seek(max(0,path.stat().st_size-131072)); tail=f.read().decode('utf-8','replace')
   iterations += [int(m.group(1)) for m in b.RESIDUAL.finditer(tail)]
   if b.FATAL.search(tail):errors.append(path.name)
  info.update(iteration=max(iterations,default=0),fatal_logs=errors)
 active.append(info)
print(json.dumps(dict(node=%r,sampled_utc=time.strftime('%%Y-%%m-%%dT%%H:%%M:%%SZ',time.gmtime()),
 rows=[{k:v.get(k) for k in ('case_id','geometry_id','mach','state','status','iteration','max_scaled_residual',
 'max_coefficient_range','min_courant','max_courant','stop_reason','monitor_request_iteration')} for v in rows],workers=active,processes=processes)))
''' % (node_remote_root(node), node)
    return json.loads(remote_python(client, code))


def status():
    split = read(ANALYSIS/'node_split_manifest.json')
    def sample(node):
        client = connection(node)
        try:
            return remote_snapshot(client, node)
        finally:
            client.close()
    with ThreadPoolExecutor(max_workers=3) as pool:
        nodes = list(pool.map(sample, NODES))
    limits = iteration_limits([r for n in nodes for r in n['rows']], split)
    summary = dict(nodes=nodes, iteration_limit_cases=limits,
        counts_by_node={n['node']: dict(Counter(r['status'] for r in n['rows'])) for n in nodes})
    save(ANALYSIS/'remote_status.json', summary)
    write_csv(ANALYSIS/'iteration_limit_cases_by_node.csv', limits, LIMIT_FIELDS)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def preflight(client, node, plan):
    code = '''import os,json,pathlib,shutil,subprocess,time
r=pathlib.Path(%r)
ps=subprocess.check_output(['ps','-eo','pid,user,comm,args'],universal_newlines=True).splitlines()[1:]
records=[s.split(None,3) for s in ps if len(s.split(None,3))==4]
jobs=[' '.join(v) for v in records if ('/fluent' in v[3] or '/fl_mpi' in v[3]) and ' -c ' not in v[3]]
conflicting=[s for s in jobs if str(r) in s or s.split(None,3)[1]==%r]
def ticks():
 v=[int(x) for x in pathlib.Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
 return sum(v),v[3]+v[4]
before=ticks();time.sleep(3);after=ticks()
cores=os.cpu_count(); idle=cores*(after[1]-before[1])/(after[0]-before[0])
print(json.dumps(dict(cores=cores,idle_cores=idle,disk_free=shutil.disk_usage(str(r.parent)).free,
 executable=os.access(%r,os.X_OK),other_fluent_jobs=jobs,conflicting_jobs=conflicting,
 existing=r.exists() and any(r.iterdir()))))
''' % (node_remote_root(node), doe.user_env('MA37B_USER_'+node), plan['spec']['fluent_bin'])
    probe = json.loads(remote_python(client, code))
    required = sum(w['nproc'] for w in plan['spec']['workers'])
    require(probe['executable'], 'Fluent24.1不可执行，节点'+node)
    require(not probe['conflicting_jobs'], '节点'+node+'存在本用户或本次目录的Fluent作业')
    require(probe['cores'] >= required and probe['idle_cores'] >= required, '节点空闲核数不足')
    require(probe['disk_free'] > sum((FLUENT/f).stat().st_size for f in plan['files'])*2+10*1024**3, '磁盘不足')
    return probe


def upload_node(client, node, plan, existing):
    import hashlib
    remote_root = node_remote_root(node)
    manifest_bytes = p.base.json_bytes(plan['manifest'])
    with client.open_sftp() as sftp:
        if existing:
            with sftp.open(remote_root+'/cases_manifest.json', 'rb') as stream:
                require(stream.read() == manifest_bytes, '远端非空目录输入不一致')
        base.deploy.mkdirs(sftp, remote_root)
        with sftp.open(remote_root+'/cases_manifest.json', 'wb') as stream:
            stream.write(manifest_bytes)
        for relative in plan['files']:
            target = remote_root+'/'+relative
            base.deploy.mkdirs(sftp, target.rsplit('/', 1)[0])
            try:
                present = sftp.stat(target).st_size == (FLUENT/relative).stat().st_size
            except OSError:
                present = False
            if not present:
                sftp.put(str(FLUENT/relative), target)
            print('[上传核对 '+node+'] '+relative, flush=True)
    expected = {f: dict(sha256=base.sha(FLUENT/f), size=(FLUENT/f).stat().st_size) for f in plan['files']}
    expected['cases_manifest.json'] = dict(sha256=hashlib.sha256(manifest_bytes).hexdigest(), size=len(manifest_bytes))
    code = '''import pathlib,json,hashlib
r=pathlib.Path(%r);expected=%r
for f,v in expected.items():
 p=r/f; h=hashlib.sha256()
 with p.open('rb') as s:
  for chunk in iter(lambda:s.read(1024*1024),b''):h.update(chunk)
 assert p.stat().st_size==v['size'] and h.hexdigest()==v['sha256'],f
print(json.dumps(dict(files=len(expected),sha256='PASS',size='PASS')))
''' % (remote_root, expected)
    checked = json.loads(remote_python(client, code))
    log = base.deploy.execute(client, 'cd '+shlex.quote(remote_root)+' && python3 -B run_fluent_batch.py --all-mach --check')
    (ANALYSIS/('remote_check_'+node+'.log')).write_text(log, encoding='utf-8')
    save(ANALYSIS/('remote_upload_'+node+'.json'), dict(node=node, cases=plan['spec']['cases'],
        meshes=len(plan['spec']['meshes']), **checked))
    return checked


def deploy():
    planner = base.specialize(base.deploy.deployment_plan, [('len(meshes)!=64', 'len(meshes)!=24')])
    plans = planner(FLUENT)
    clients = {}
    probes = {}
    try:
        # 三节点均通过预检后才上传和启动；现有Fluent作业保持原状。
        for node, plan in plans.items():
            client = clients[node] = connection(node)
            probes[node] = preflight(client, node, plan)
            save(ANALYSIS/'remote_preflight.json', probes)
        launched = {}
        for node, plan in plans.items():
            client = clients[node]
            checked = upload_node(client, node, plan, probes[node]['existing'])
            remote_root = node_remote_root(node)
            commands = []
            for w in plan['spec']['workers']:
                command = 'nohup python3 -u '+shlex.quote(remote_root+'/run_ma37b_rt_node_worker.py')+' --node '+node+' --worker '+str(w['worker'])
                commands.append(command+' < /dev/null > '+shlex.quote(remote_root+'/results_analysis/'+w['name']+'.log')+' 2>&1 & echo $!')
            prefix = 'cd '+shlex.quote(remote_root)+'\nunset MA37B_SSH_PASSWORD\nexport FLUENT_BIN='+shlex.quote(plan['spec']['fluent_bin'])+'\nmkdir -p results_analysis\n'
            prefix += 'export PATH='+shlex.quote(plan['spec']['fluent_bin'].rsplit('/', 1)[0])+':"$PATH"\n'
            if plan['spec'].get('license_server'):
                prefix += 'export ANSYSLMD_LICENSE_FILE='+shlex.quote(plan['spec']['license_server'])+'\n'
            out = base.deploy.execute(client, prefix+'\n'.join(commands))
            launched[node] = dict(upload=checked, worker_pids=[int(v) for v in out.split()])
            save(ANALYSIS/'remote_launch_status.json', dict(status='LAUNCHED_VERIFY_PENDING', nodes=launched))
        print('四个nohup worker已启动；60秒后核对实际迭代。', flush=True)
        time.sleep(60)
        snapshot = status()
        try:
            validate_launch(snapshot, read(ANALYSIS/'node_split_manifest.json'))
        except ValueError:
            time.sleep(60)
            snapshot = status()
        save(ANALYSIS/'remote_launch_status.json', dict(status='LAUNCHED', nodes=launched, verification=snapshot))
        validate_launch(snapshot, read(ANALYSIS/'node_split_manifest.json'))
        save(ANALYSIS/'remote_launch_status.json', dict(status='RUNNING_VERIFIED', nodes=launched, verification=snapshot))
        return snapshot
    finally:
        for client in clients.values():
            client.close()


def validate_launch(snapshot, split):
    require({n['node'] for n in snapshot['nodes']} == set(NODES), '启动验证缺少节点')
    for n in snapshot['nodes']:
        workers = {w['worker']: w for w in n['workers']}
        expected = split['nodes'][n['node']]['workers']
        require(set(workers) == {w['worker'] for w in expected}, 'worker数目不符')
        for w in expected:
            actual = workers[w['worker']]
            require(actual['alive'] and actual['nproc'] == w['nproc'] and
                actual['observed_thread_counts'] == [w['nproc']], w['name']+'进程/核数尚未确认')
            require(actual.get('iteration', 0) > 0 and not actual.get('fatal_logs'), w['name']+'尚未确认干净迭代')
    return True


def validate_models(models, rows, cases):
    require(len(rows) == len({r['case_id'] for r in rows}) == 60, '原生结果须完整60例')
    require({r['case_id'] for r in rows} == {c['case_id'] for c in cases}, '存在外部算例或缺例')
    require(len(models) == len({(int(m['geometry_id']), float(m['mach'])) for m in models}) == 10, '模型须为10组')
    for m in models:
        sid, ma = int(m['geometry_id']), float(m['mach'])
        selected_cases = [c for c in cases if c['geometry_id'] == sid and c['mach'] == ma]
        selected_rows = [r for r in rows if int(r['geometry_id']) == sid and float(r['mach']) == ma]
        require(len(selected_cases) == len(selected_rows) == 6, '六状态不完整')
        check_rows = base.specialize(base.validate_stage_b, [('len(rows) == 30', 'len(rows) == 6'),
            ("len({r['case_id'] for r in rows}) == 30", "len({r['case_id'] for r in rows}) == 6")])
        check_rows(selected_rows, selected_cases)
        check_models = base.specialize(base.validate_models, [('validate_stage_b(rows, cases)', 'None'),
            ('len(models) == 5', 'len(models) == 1'),
            ('{v[0] for v in FLIGHTS}', '{float(models[0]["mach"])}')])
        check_models([m], selected_rows, selected_cases)
    expected = {c['case_id']: c for c in cases}
    for r in rows:
        c = expected[r['case_id']]
        for key in ('density_kg_m3', 'velocity_m_s', 'pressure_pa', 'temperature_k',
                    'bare_mass_kg', 'nonstructural_mass_kg', 'total_mass_kg'):
            require(math.isclose(float(r[key]), c[key], rel_tol=1e-9, abs_tol=1e-12), '物理输入失配：'+key)
        require(math.isclose(.5*c['density_kg_m3']*c['velocity_m_s']**2, c['q_pa'], rel_tol=1e-12), '动压缩放错误')
    require({r['case_id'] for r in rows} == {c['case_id'] for c in cases}, '存在外部算例或缺例')
    return True


def collect():
    split = read(ANALYSIS/'node_split_manifest.json')
    all_rows, all_models, transfers = [], [], []
    fields = LIMIT_FIELDS
    write_csv(ANALYSIS/'iteration_limit_cases_by_node.csv', [], fields)
    save(ANALYSIS/'collection_summary.json', dict(validated=False, iteration_limit_cases=[], transfers=[]))
    for node in NODES:
        remote_root = node_remote_root(node)
        client = connection(node)
        try:
            code = '''import pathlib,os,sys,json,hashlib
r=pathlib.Path(%r);os.chdir(str(r));sys.path.insert(0,str(r))
import run_fluent_batch as b
cases=b.read_json(r/b.MANIFEST)['cases'];b.export_results(cases,{c['case_id'] for c in cases},0.)
files=[]
for p in (r/'results_analysis').iterdir():
 if p.name.startswith(%r) and p.suffix in ('.csv','.json'):
  files.append(dict(name=p.name,size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
print(json.dumps(files))
''' % (remote_root, FLUENT.name+'_')
            files = json.loads(remote_python(client, code).splitlines()[-1])
            require(files, '节点缺少轻量汇总')
            target = ANALYSIS/('node_'+node)
            target.mkdir(exist_ok=True)
            with client.open_sftp() as sftp:
                for f in files:
                    name = f['name']
                    require(Path(name).name == name and Path(name).suffix in ('.csv', '.json'), '禁止下载非CSV/JSON')
                    path = target/name
                    sftp.get(remote_root+'/results_analysis/'+name, str(path))
                    require(path.stat().st_size == f['size'] and base.sha(path) == f['sha256'], '下载校验失败')
                    transfers.append(dict(node=node, **f))
            node_cases = [c for c in read(FLUENT/'cases_manifest.json')['cases'] if c['case_id'] in
                          {cid for w in split['nodes'][node]['workers'] for cid in w['case_ids']}]
            scope = 'Ma'+'_'.join(format(ma, 'g').replace('.', 'p') for ma in sorted({c['mach'] for c in node_cases}))
            prefix = FLUENT.name+'_'+scope
            rows = csv_rows(target/(prefix+'_coefficients.csv'))
            expected = {cid for w in split['nodes'][node]['workers'] for cid in w['case_ids']}
            require({r['case_id'] for r in rows} == expected and len(rows) == len(expected), '节点责任算例不符')
            all_rows.extend(rows)
            limits = iteration_limits(all_rows, split)
            write_csv(ANALYSIS/'iteration_limit_cases_by_node.csv', limits, fields)
            save(ANALYSIS/'collection_summary.json', dict(iteration_limit_cases=limits,
                transfers=transfers, validated=False, counts=dict(Counter(r['status'] for r in all_rows))))
            all_models.extend(csv_rows(target/(prefix+'_model_coefficients.csv')))
        finally:
            client.close()
    limits = iteration_limits(all_rows, split)
    write_csv(ANALYSIS/'iteration_limit_cases_by_node.csv', limits, LIMIT_FIELDS)
    save(ANALYSIS/'collection_summary.json', dict(iteration_limit_cases=limits, transfers=transfers,
        counts=dict(Counter(r['status'] for r in all_rows)), validated=False))
    validate_models(all_models, all_rows, read(FLUENT/'cases_manifest.json')['cases'])
    for r in all_rows:
        iteration = float(r['iteration'])
        require(math.isfinite(iteration) and iteration.is_integer() and 800 <= iteration <= 3000,
                '保存迭代步无效')
        for metric in ('max_scaled_residual', 'max_coefficient_range', 'min_courant', 'max_courant'):
            require(math.isfinite(float(r[metric])) and float(r[metric]) >= 0, '保存数值指标非有限：'+metric)
        if r['status'] == 'ITERATION_LIMIT_SAVED':
            require(iteration == 3000, '迭代上限状态未达到3000步')
        else:
            require(float(r['max_coefficient_range']) <= 1e-4, '监控收敛窗口超限')
    references = {(int(r['geometry_id']), float(r['mach'])): r for r in all_rows if r['state'] == 'REF'}
    for m in all_models:
        ref = references[int(m['geometry_id']), float(m['mach'])]
        m.update({k: ref[k] for k in ('sref_m2', 'cref_m', 'bref_m', 'q_pa', 'velocity_m_s',
            'moment_ref_X_BASIC_m', 'moment_ref_Y_BASIC_m', 'moment_ref_Z_BASIC_m')})
    write_csv(ANALYSIS/'native_coefficients.csv', all_rows)
    write_csv(ANALYSIS/'native_model_coefficients.csv', all_models)
    save(ANALYSIS/'collection_summary.json', dict(iteration_limit_cases=limits, transfers=transfers,
        counts=dict(Counter(r['status'] for r in all_rows)), validated=True, cases=60, model_groups=10,
        model_sha256=base.sha(ANALYSIS/'native_model_coefficients.csv')))


def stage_a_report():
    mass_rows = csv_rows(ANALYSIS/'structure_mass_properties.csv')
    comparison = csv_rows(ANALYSIS/'mass_surrogate_comparison.csv')
    points = csv_rows(ANALYSIS/'reference_points.csv')
    mesh = read(ANALYSIS/'pointwise_validation.json')
    launch = read(ANALYSIS/'remote_launch_status.json') if (ANALYSIS/'remote_launch_status.json').exists() else {}
    lines = ['# 第三章采用变构策略的原生几何、质量与气动准备', '',
        '固定与分工况变构策略的六个连续外形已建立独立原生模型。六个外形的裸质量保持为31665.30723232659 kg，'
        '原生质心和惯量随变构变化；24份12壁面体网格组成十个工况组、60个Fluent六状态算例。', '',
        '在共同硬件与4000 kg非结构质量预算下，质量守恒使后续性能差异可归因于变构几何、气动力与控制整定。'
        '质量代理与原生模型的质心最大差异为 %.12f m，惯量张量最大相对差异为 %.8f%%。' %
        (max(float(r['cg_error_norm_m']) for r in comparison),
         100*max(float(r['inertia_relative_frobenius']) for r in comparison)), '',
        '| 外形 | 裸质量/kg | 裸质心纵向/m | 裸质心高度/m |', '| :--- | ---: | ---: | ---: |']
    for r in mass_rows:
        lines.append('| G%s | %.9f | %.9f | %.9f |' %
            (r['shape_id'], float(r['bare_mass_kg']), float(r['cg_x_m']), float(r['cg_z_m'])))
    validation = csv_rows(ANALYSIS/'structure_validation_summary.csv')
    inherited = max(int(r['inherited_fuselage_failed_samples']) for r in validation)
    if inherited:
        lines += ['', '翼、尾、方向舵的全部包容采样通过；每个外形保留冻结机身的%d个包容超限采样，'
            '相对冻结基准没有新增恶化，硬件身份与逐单元质量保持。' % inherited]
    lines += ['', '原生参考攻角按 $L=n_zmg$ 求取，动压和质量使用当前映射后的实算值。'
        'CBAERO形成21个建模系数；亚音速侧向侧滑增量由FastPanel提供。', '',
        '| 外形 | $\\mathrm{Ma}$ | $\\alpha_{\\mathrm{ref}}/{}^\\circ$ |', '| :--- | ---: | ---: |']
    for r in points:
        lines.append('| G%s | %g | %.10f |' % (r['shape_id'], float(r['mach']), float(r['alpha_ref_deg'])))
    lines += ['', 'Pointwise逐面核对源表面与12区标签，24份网格均有正最小单元体积及棱柱层。'
        '最小单元体积为 %.9g mm3，完整质量数据见 `pointwise_validation.json`。' %
        min(v['min_cell_volume_mm3'] for v in mesh['meshes']), '',
        '3389承担36例，两个64核worker各18例；6001承担12例、44核；6002承担12例、36核。'
        '六状态组保持完整，节点各上传8份网格。', '',
        '远端部署状态：'+launch.get('status', '尚未部署')+'。启动证据见 `remote_launch_status.json`，'
        '实时状态及逐节点迭代上限记录见 `remote_status.json` 与 `iteration_limit_cases_by_node.csv`。', '',
        'Stage B以齐全的60例CSV/JSON为输入，比较继承与重整定权重下的 $K_A$、$J_C$、配平、'
        '$\\mathrm{SM}$、$\\det(L,N)$ 及三通道裕度，采用第三章15/20 s冻结点指令。']
    (ANALYSIS/'MA37B_RT_Morph_Knee_backsub_stage_a_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def finish_stage_a():
    structure = csv_rows(ANALYSIS/'structure_validation_summary.csv')
    aero = csv_rows(ANALYSIS/'cbaero_model_coefficients.csv')
    mesh = read(ANALYSIS/'pointwise_validation.json')
    cases = read(FLUENT/'cases_manifest.json')['cases']
    require(len(structure) == 6 and len(aero) == 10 and mesh['completed'] == 24 and mesh['failed'] == 0,
            'Stage A产物不完整')
    split_manifest(cases)
    summary = dict(status='LOCAL_NATIVE_PREPARATION_COMPLETED', geometries=6, surfaces=30,
        operating_pairs=10, cbaero_projects=50, fastpanel_projects=2, meshes=24, cases=60,
        full_structural_containment=all(r['full_containment_status'] == 'PASS' for r in structure),
        inherited_fuselage_failed_samples_by_geometry={r['geometry_id']: int(r['inherited_fuselage_failed_samples']) for r in structure},
        wing_tail_rudder_failed_samples=sum(int(r['wing_tail_rudder_failed_samples']) for r in structure),
        stage_b='READY_WAITING_REMOTE_COMPLETION')
    save(ANALYSIS/'stage_a_validation.json', summary)
    save(ANALYSIS/'analysis_summary.json', summary)
    stage_a_report()
    notes()
    return summary


def settling_time(time, response, hold_end, band=.02):
    """从指令起始1秒计时，误差带内持续到保持段末端。"""
    import numpy as np
    selected = (time >= 1.) & (time <= hold_end)
    t, y = time[selected], response[selected]
    outside = np.flatnonzero(np.abs(y-1.) > band)
    if not len(t) or not np.isfinite(y).all() or (len(outside) and outside[-1] == len(t)-1):
        return math.inf
    return float(t[outside[-1]+1]-1.) if len(outside) else 0.


def number(value):
    value = float(value)
    if math.isnan(value):
        return '缺失'
    if math.isinf(value):
        return r'$\infty$' if value > 0 else r'$-\infty$'
    if value != 0 and (abs(value) < .001 or abs(value) >= 1e5):
        mantissa, exponent = ('%.4e' % value).split('e')
        return '$%s\\times10^{%d}$' % (mantissa, int(exponent))
    return ('%.6f' % value).rstrip('0').rstrip('.')


def validate_vnote(paths):
    checked = 0
    for path in paths:
        text = Path(path).read_text(encoding='utf-8')
        fenced = False
        block = False
        for line in text.splitlines():
            if line.startswith('```'):
                fenced = not fenced
                continue
            if fenced:
                continue
            clean = re.sub(r'`[^`]*`', '', line)
            require(not any(t in clean for t in (r'\(', r'\)', r'\[', r'\]')), 'VNote定界符：'+str(path))
            require(not re.search('[αβγδΔφϕΛΓ≤≥≡²³]', clean), 'VNote裸符号：'+str(path))
            if clean.strip() == '$$':
                block = not block
                continue
            if block:
                continue
            require(clean.count('$') % 2 == 0, 'VNote行内公式未闭合：'+str(path))
            fragments = clean.split('$')
            for formula in fragments[1::2]:
                require(formula and formula == formula.strip() and '|' not in formula,
                        'VNote公式空格或表格竖线：'+str(path))
                require(formula.count('{') == formula.count('}'), 'VNote公式花括号：'+str(path))
            outside = ''.join(fragments[::2])
            require(not re.search(r'\b\d+(?:\.\d+)?[eE][+-]\d+\b', outside), 'VNote裸科学计数法：'+str(path))
        require(not fenced and not block, 'VNote块未闭合：'+str(path))
        checked += 1
    return dict(status='PASS', files=checked)


def plot_stage_b():
    """仅从冻结CSV绘制7组PNG/PDF，不修改数值、报告或状态文件。"""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = csv_rows(ANALYSIS/'native_replay_comparison.csv')
    keys = ('P_F_R_star_knee', 'P_M_R_star_knee')
    modes = ('Surrogate_inherited', 'Native_inherited', 'Native_retuned')
    labels = ('Surrogate / inherited', 'Native / inherited', 'Native / retuned')
    colors = ('#276494', '#d87824', '#22845a')
    lookup = {(r['strategy'], float(r['Mach']), r['model']): r for r in rows}
    trajectories = {}
    for row in rows:
        for trial in (1, 2):
            file = ANALYSIS/('G%d_Ma%g_%s_input%d.csv' %
                (int(row['geometry_id']), float(row['Mach']), row['model'], trial))
            trajectories[row['strategy'], float(row['Mach']), row['model'], trial] = np.genfromtxt(
                file, delimiter=',', names=True, encoding='utf-8-sig')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 300, 'axes.grid': True, 'grid.alpha': .2})
    figures = []
    def export(fig, stem):
        fig.savefig(ANALYSIS/(stem+'.png'), dpi=300, bbox_inches='tight')
        fig.savefig(ANALYSIS/(stem+'.pdf'), bbox_inches='tight')
        plt.close(fig)
        figures.append(stem+'.png')
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    for i, key in enumerate(keys):
        for j, metric in enumerate(('LD', 'J_Ck')):
            for mode, label, color in zip(modes, labels, colors):
                if metric == 'LD' and mode == modes[2]:
                    continue
                data = [lookup[key, ma, mode] for ma, _, _ in FLIGHTS]
                axes[i, j].plot([ma for ma, _, _ in FLIGHTS], [float(r[metric]) for r in data],
                                linestyle='--' if mode == modes[0] else '-',
                                marker='s' if mode == modes[0] else 'o', ms=4.2,
                                markerfacecolor='none' if mode == modes[0] else color,
                                markeredgewidth=1.1, label=label, color=color,
                                zorder=4 if mode == modes[0] else 3)
            axes[i, j].set(xlabel='Mach', ylabel='Trimmed L/D' if metric == 'LD' else r'$J_{C,k}$',
                           title=('$P_F^{R*}$' if i == 0 else '$P_M^{R*}$'))
            axes[i, j].legend(fontsize=8)
    export(fig, 'native_performance_comparison')
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    for ax, metric, label in zip(axes.flat, ('trim_elevator_deg', 'SM', 'detLN', 'Cn_beta_dyn'),
        (r'$\delta_{e,\mathrm{trim}}$ [deg]', 'Static margin', r'$\det(L,N)$', r'$C_{n\beta,\mathrm{dyn}}$')):
        for i, key in enumerate(keys):
            for mode, style in zip(modes[:2], ('--', '-')):
                data = [lookup[key, ma, mode] for ma, _, _ in FLIGHTS]
                ax.plot([ma for ma, _, _ in FLIGHTS], [float(r[metric]) for r in data], style,
                    marker='o' if i == 0 else 's', ms=4, color=colors[i],
                    label=('PF' if i == 0 else 'PM')+' / '+('surrogate' if mode == modes[0] else 'native'))
        ax.set(xlabel='Mach', ylabel=label); ax.legend(fontsize=8)
    export(fig, 'native_static_comparison')
    for ma, _, _ in FLIGHTS:
        duration = 20. if ma >= 8 else 15.
        beta_limit = .99 if ma == .6 else (1.2 if ma == 12 else 1.5)
        fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2))
        fig.subplots_adjust(left=.075, right=.985, bottom=.085, top=.755, wspace=.34, hspace=.36)
        response_handles = []
        control_handles = []
        for i, key in enumerate(keys):
            for mode, label, color in zip(modes, labels, colors):
                pitch = trajectories[key, ma, mode, 1]
                roll = trajectories[key, ma, mode, 2]
                require(pitch['time_s'][0] == 0 and pitch['time_s'][-1] == duration
                        and roll['time_s'][0] == 0 and roll['time_s'][-1] == duration,
                        '响应图时间窗须为精确15/20秒')
                style = '--' if mode == modes[0] else '-'
                line, = axes[i, 0].plot(pitch['time_s'],
                    np.rad2deg(pitch['alpha_rad']-pitch['alpha_rad'][0]),
                    color=color, linestyle=style, lw=1.35)
                axes[i, 1].plot(roll['time_s'], np.rad2deg(roll['phi_rad']-roll['phi_rad'][0]),
                               color=color, linestyle=style, lw=1.35)
                axes[i, 2].plot(roll['time_s'], np.rad2deg(roll['beta_rad']),
                               color=color, linestyle=style, lw=1.35)
                if i == 0:
                    response_handles.append(line)
            hold, end = (10.5, 11.) if ma >= 8 else (8., 8.5)
            time = pitch['time_s']
            command = np.minimum(np.clip((time-1.)/.5, 0, 1), np.clip((end-time)/(end-hold), 0, 1))
            command_line, = axes[i, 0].plot(time, 2*command, 'k--', lw=1.)
            axes[i, 1].plot(time, 5*command, 'k--', lw=1.)
            limit_line = axes[i, 2].axhline(beta_limit, color='#6b7280', ls='--', lw=1., alpha=.6)
            axes[i, 2].axhline(-beta_limit, color='#6b7280', ls='--', lw=1., alpha=.6)
            axes[i, 2].margins(y=.12)
            roll = trajectories[key, ma, modes[2], 2]
            for field, label, color in zip(('de_rad', 'da_rad', 'dr_rad'),
                    (r'$\Delta\delta_e$', r'$\Delta\delta_a$', r'$\Delta\delta_r$'), colors):
                line, = axes[i, 3].plot(roll['time_s'], np.rad2deg(roll[field]-roll[field][0]),
                                       color=color, lw=1.35)
                if i == 0:
                    control_handles.append(line)
            for j in range(4):
                axes[i, j].set(xlabel='Time [s]', xlim=(0., duration))
            for j, label in enumerate((r'$\Delta\alpha$ [deg]', r'$\Delta\phi$ [deg]',
                                      r'$\beta$ [deg]', r'$\Delta\delta$ [deg]')):
                axes[i, j].set_ylabel(label)
            position = axes[i, 0].get_position()
            fig.text(.016, (position.y0+position.y1)/2,
                     (r'$P_F^{R*}$' if i == 0 else r'$P_M^{R*}$')+' (Knee)',
                     rotation=90, va='center', ha='center', fontsize=12)
        for ax, title in zip(axes[0], ('Pure-pitch response', 'Roll response',
                                      'Roll-input sideslip', 'Roll-input controls (native retuned)')):
            ax.set_title(title, fontsize=11, pad=12)
        fig.suptitle('Mach %g: adopted Knee strategies | three-channel LQI' % ma, y=.985, fontsize=15)
        fig.legend([command_line]+response_handles, ['Command']+list(labels),
                   loc='upper center', bbox_to_anchor=(.53, .935), ncol=4,
                   frameon=False, fontsize=10, columnspacing=2.5, handlelength=3.)
        fig.legend(control_handles+[limit_line],
                   [r'$\Delta\delta_e$', r'$\Delta\delta_a$', r'$\Delta\delta_r$',
                    r'$\beta$ limit ($\pm %g^\circ$)' % beta_limit],
                   loc='upper center', bbox_to_anchor=(.53, .877), ncol=4,
                   frameon=False, fontsize=10, columnspacing=3., handlelength=3.)
        # 渲染后按像素核对共享图例，保证不侵入曲线区域或子图标题。
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        top = max(ax.title.get_window_extent(renderer).y1 for ax in axes.flat)
        clearance = min(legend.get_window_extent(renderer).y0-top for legend in fig.legends)
        require(clearance >= 12, '共享图例与子图标题间距不足')
        for legend in fig.legends:
            box = legend.get_window_extent(renderer)
            require(box.x0 >= 8 and box.x1 <= fig.bbox.width-8 and box.y1 <= fig.bbox.height-8,
                    '共享图例超出画布')
            require(all(not box.overlaps(ax.get_window_extent(renderer)) for ax in axes.flat),
                    '共享图例覆盖曲线区域')
        require(all(ax.get_legend() is None for ax in axes.flat), '响应图不得包含内部图例')
        require([len(axes[0, j].lines) for j in range(4)] == [4, 4, 5, 3],
                '三通道响应、侧滑限值或控制通道数量不符')
        export(fig, 'native_responses_Ma'+format(ma, 'g').replace('.', 'p'))
        print('[绘图] Ma %g：2x4，共享图例最小净距 %.1f px（300 DPI）' %
              (ma, clearance*3), flush=True)
    return figures


def finish_stage_b():
    import numpy as np
    rows = csv_rows(ANALYSIS/'native_replay_comparison.csv')
    require(len(rows) == 30, '应有30个方案/工况/模型回放记录')
    collection = read(ANALYSIS/'collection_summary.json')
    summary = read(ANALYSIS/'chapter3_rt_morph_knee_backsub_summary.json')
    keys = ('P_F_R_star_knee', 'P_M_R_star_knee')
    modes = ('Surrogate_inherited', 'Native_inherited', 'Native_retuned')
    native_rows = csv_rows(ANALYSIS/'native_coefficients.csv')
    trajectories = {}
    for row in rows:
        sid, ma = int(row['geometry_id']), float(row['Mach'])
        for trial in (1, 2):
            file = ANALYSIS/('G%d_Ma%g_%s_input%d.csv' % (sid, ma, row['model'], trial))
            h = np.genfromtxt(file, delimiter=',', names=True, encoding='utf-8-sig')
            require(len(h) == round(float(row['duration_s'])/.002)+1, '回放时间窗不完整')
            require(all(np.isfinite(h[n]).all() for n in h.dtype.names), '回放历史非有限')
            trajectories[row['strategy'], ma, row['model'], trial] = h
        pitch = trajectories[row['strategy'], ma, row['model'], 1]
        roll = trajectories[row['strategy'], ma, row['model'], 2]
        phi = np.rad2deg(roll['phi_rad']-roll['phi_rad'][0])/5.
        row['roll_settling_2pct_s'] = settling_time(roll['time_s'], phi, 10.5 if ma >= 8 else 8.)
        row['pitch_end_error_pct'] = abs(np.rad2deg(pitch['alpha_rad'][-1]-pitch['alpha_rad'][0])/2.)*100
    write_csv(ANALYSIS/'native_replay_comparison.csv', rows)
    lookup = {(r['strategy'], float(r['Mach']), r['model']): r for r in rows}
    metrics = ['LD', 'LD_ratio', 'J_Ck', 'trim_elevator_deg', 'SM', 'detLN', 'Cn_beta_dyn',
        'GM_e_dB', 'GM_a_dB', 'GM_r_dB', 'PM_e_deg', 'PM_a_deg', 'PM_r_deg', 'pitch_t90_s',
        'roll_t90_s', 'roll_settling_2pct_s', 'pitch_overshoot_pct', 'roll_overshoot_pct',
        'pitch_hold_error_pct', 'pitch_end_error_pct', 'roll_hold_error_pct', 'roll_end_error_pct',
        'roll_undershoot_deg', 'beta_peak_deg', 'roll_beta_peak_deg', 'pitch_dr_peak_deg',
        'pitch_da_peak_deg', 'pitch_beta_peak_deg', 'pitch_phi_peak_deg']
    differences = []
    for row in rows:
        if row['model'] == modes[0]:
            continue
        reference = lookup[row['strategy'], float(row['Mach']), modes[0]]
        for metric in metrics:
            a, b = float(reference[metric]), float(row[metric])
            delta = 0. if a == b else b-a
            differences.append(dict(strategy=row['strategy'], geometry_id=row['geometry_id'], Mach=row['Mach'],
                model=row['model'], metric=metric, surrogate=a, native=b, delta=delta,
                relative_error_pct=100*delta/abs(a) if math.isfinite(delta) and math.isfinite(a) and a != 0 else ''))
    write_csv(ANALYSIS/'surrogate_native_discrepancies.csv', differences)
    figures = plot_stage_b()
    def flag(row, key):
        return str(row[key]).lower() in ('true', '1')
    aggregates = []
    for key in keys:
        for mode in modes:
            group = [lookup[key, ma, mode] for ma, _, _ in FLIGHTS]
            aggregates.append(dict(strategy=key, model=mode, K_A=sum(float(r['LD_ratio']) for r in group)/5,
                J_C=sum(float(r['J_Ck']) for r in group)/5, feasible_machs=sum(flag(r, 'all_feasible') for r in group),
                all_feasible=all(flag(r, 'all_feasible') for r in group)))
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return 'Inf' if value > 0 else ('-Inf' if value < 0 else None)
        return value
    boolean_fields = {'static_feasible', 'no_saturation', 'finite_bounded', 'de_sample_covered',
        'da_sample_covered', 'dr_sample_covered', 'negative_de_unmeasured', 'pitch_decoupling_pass',
        'flying_quality_pass', 'r1_pass', 'all_feasible', 'R1_feasible'}
    typed_rows = []
    for row in rows:
        typed = {}
        for name, value in row.items():
            if name in boolean_fields:
                typed[name] = flag(row, name)
            elif name in ('model', 'strategy', 'K_json'):
                typed[name] = value
            else:
                typed[name] = float(value)
        typed_rows.append(typed)
    pf, pm = [next(r for r in aggregates if r['strategy'] == key and r['model'] == modes[2]) for key in keys]
    tradeoff = dict(PM_vs_PF_KA_change_pct=100*(pm['K_A']/pf['K_A']-1),
                   PM_vs_PF_JC_change_pct=100*(pm['J_C']/pf['J_C']-1))
    coverage = {mode: {field: sum(flag(r, field) for r in rows if r['model'] == mode)
        for field in ('de_sample_covered', 'da_sample_covered', 'dr_sample_covered', 'no_saturation')}
        for mode in modes}
    summary.update(status='COMPLETED', strategies=aggregates, per_mach=clean(typed_rows), native_retuned_tradeoff=tradeoff,
        sample_coverage_counts=coverage,
        discrepancies=clean(differences), figures=figures, figure_dpi=300,
        collection=dict(cases=60, model_groups=10, files=len(collection['transfers']),
            downloaded_bytes=sum(t['size'] for t in collection['transfers']), flow_files_downloaded=0),
        iteration_limit_cases=collection['iteration_limit_cases'], iteration_limit_count=len(collection['iteration_limit_cases']),
        iteration_limit_count_by_node={n: sum(r['node'] == n for r in collection['iteration_limit_cases']) for n in NODES},
        roll_settling_definition='2 percent band continuously maintained to hold end, measured from command onset at 1 s')
    save(ANALYSIS/'chapter3_rt_morph_knee_backsub_summary.json', clean(summary))
    lines = ['# 第三章采用变构策略的原生气动闭环回代', '',
        '在原生六状态局部气动模型的冻结点R1判据下，采用外形的气动效率预测总体接近原生结果，而闭环可行性对局部舵效与动态耦合偏差更敏感。'
        '继承权重的原生回放有%d/10个工况满足全部既定约束；采用相同原生模型重整定8维权重后为%d/10。' %
        (sum(flag(r, 'all_feasible') for r in rows if r['model'] == modes[1]),
         sum(flag(r, 'all_feasible') for r in rows if r['model'] == modes[2])), '',
        '| 策略 | 模型与权重 | $K_A$ | $J_C$ | 可行工况数 |', '| :--- | :--- | ---: | ---: | ---: |']
    short = dict(zip(modes, ('代理／继承', '原生／继承', '原生／重整定')))
    for r in aggregates:
        lines.append('| %s | %s | %s | %s | %d/5 |' %
            ('$P_F^{R*}$' if r['strategy'] == keys[0] else '$P_M^{R*}$', short[r['model']],
             number(r['K_A']), number(r['J_C']), r['feasible_machs']))
    errors = [abs(r['relative_error_pct']) for r in differences if r['model'] == modes[1] and r['metric'] == 'LD']
    lines += ['', '十个工况的配平升阻比最大相对代理偏差为%s%%。原生重整定后，相对固定策略，变构策略的 $K_A$ '
        '增加%s%%，$J_C$ 增加%s%%；本组采用点表现为气动效率与闭环代价之间的权衡。' %
        (number(max(errors)), number(tradeoff['PM_vs_PF_KA_change_pct']), number(tradeoff['PM_vs_PF_JC_change_pct'])), '',
        '继承权重下的六个失败工况均触发饱和判据，变构策略高马赫工况还受侧滑峰值约束。'
        '这些工况的静态配平和线性裕度仍满足既定门限，说明接近的气动效率预测不能保证饱和约束下的非线性闭环品质。'
        '权重重整定在保持硬件、外形与配平不变时恢复了零饱和和全部约束，通过性与代价分别列示。']
    lines += ['', 'R1使用第三章既定行程、速率与品质门限；气动舵偏样本覆盖另列，原生重整定的升降舵、副翼、方向舵覆盖数分别为%d/10、%d/10、%d/10。'
        '超出采样舵偏的时程沿用该局部模型外推，其回放通过性对应模型内判据。' %
        tuple(coverage[modes[2]][field] for field in ('de_sample_covered', 'da_sample_covered', 'dr_sample_covered'))]
    lines += ['', '![气动效率与闭环代价](native_performance_comparison.png)', '',
        '## 原生数据保存状态与迭代上限逐节点清单', '',
        '三节点四个worker均已结束，60个算例均已保存。本批 `ITERATION_LIMIT_SAVED` 为%d例，'
        '逐节点计数如下；完整节点、worker、迭代步、残差及窗口指标见 `iteration_limit_cases_by_node.csv`。' % len(collection['iteration_limit_cases']), '',
        '| 节点 | 已保存例数 | 监控提前收敛 | 达到最终迭代上限 |', '| :--- | ---: | ---: | ---: |']
    for n in NODES:
        group = [r for r in native_rows if r['case_id'] in {c for w in read(ANALYSIS/'node_split_manifest.json')['nodes'][n]['workers'] for c in w['case_ids']}]
        lines.append('| %s | %d | %d | %d |' % (n, len(group), sum(r['status'] == 'MONITOR_CONVERGED' for r in group),
            sum(r['status'] == 'ITERATION_LIMIT_SAVED' for r in group)))
    if collection['iteration_limit_cases']:
        lines += ['', r'| 节点 | worker | 算例 | 外形 | $\mathrm{Ma}$ | 状态 | 迭代步 | 最大残差 | 最大系数窗口峰峰值 |',
                  '| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: |']
        for r in collection['iteration_limit_cases']:
            lines.append('| %s | `%s` | `%s` | G%s | %s | `%s` | %s | %s | %s |' %
                (r['node'], r['worker_process'], r['case_id'], r['geometry_id'], r['mach'], r['status'], r['iteration'],
                 number(r['max_scaled_residual']), number(r['max_coefficient_range'])))
    lines += ['', '本批采用六分量系数窗口收敛判据，保存步数为%d–%d，最大系数窗口峰峰值为%s，最大尺度残差为%s；'
        '残差与系数窗口指标分别保留在原生系数表。' %
        (min(int(r['iteration']) for r in native_rows), max(int(r['iteration']) for r in native_rows),
         number(max(float(r['max_coefficient_range']) for r in native_rows)),
         number(max(float(r['max_scaled_residual']) for r in native_rows))), '',
        '## 配平、静稳与侧向控制匹配', '',
        '下表每格按“代理／原生”排列；继承与重整定使用同一原生配平和气动模型，控制权重不改变静态效率。', '',
        r'| 策略 | $\mathrm{Ma}$ | $(L/D)_k$ | $\delta_{e,\mathrm{trim}}/{}^\circ$ | $\mathrm{SM}$ | $\det(L,N)$ | $C_{n\beta,\mathrm{dyn}}$ |',
        '| :--- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key in keys:
        for ma, _, _ in FLIGHTS:
            s, n = [lookup[key, ma, mode] for mode in modes[:2]]
            values = ['%s / %s' % (number(s[k]), number(n[k])) for k in ('LD', 'trim_elevator_deg', 'SM', 'detLN', 'Cn_beta_dyn')]
            lines.append('| %s | %g | %s |' % ('$P_F^{R*}$' if key == keys[0] else '$P_M^{R*}$', ma, ' | '.join(values)))
    lines += ['', '![静态匹配](native_static_comparison.png)', '',
        '## 三通道闭环品质与重整定', '',
        '升降舵、副翼和方向舵构成三输入LQI，8个增广状态接三组二阶舵机后为14状态。'
        '低中马赫回放15 s，高马赫采用对称20 s指令。保持段末端分别为8 s和10.5 s；'
        '下列达到时间从指令起始1 s计时，2%误差带稳定时间要求持续保持到保持段末端。', '',
        r'| 策略 | $\mathrm{Ma}$ | 评价 | 俯仰90%达到/s | 滚转90%达到/s | 滚转2%稳定/s | 俯仰超调/% | 滚转超调/% | 全部约束 |',
        '| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |']
    for row in rows:
        values = [number(row[k]) for k in ('pitch_t90_s', 'roll_t90_s', 'roll_settling_2pct_s', 'pitch_overshoot_pct', 'roll_overshoot_pct')]
        lines.append('| %s | %g | %s | %s | %s |' % ('$P_F^{R*}$' if row['strategy'] == keys[0] else '$P_M^{R*}$',
            float(row['Mach']), short[row['model']], ' | '.join(values), '通过' if flag(row, 'all_feasible') else '未通过'))
    lines += ['', r'| 策略 | $\mathrm{Ma}$ | 评价 | 俯仰保持/末端误差/% | 滚转保持/末端误差/% | 滚转负向峰值/度 | 侧滑峰值/度 | 纯俯仰解耦 | 零饱和 |',
        '| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |']
    for row in rows:
        values = ['%s / %s' % (number(row[a]), number(row[b])) for a, b in
            (('pitch_hold_error_pct', 'pitch_end_error_pct'), ('roll_hold_error_pct', 'roll_end_error_pct'))]
        lines.append('| %s | %g | %s | %s | %s | %s | %s | %s |' % ('$P_F^{R*}$' if row['strategy'] == keys[0] else '$P_M^{R*}$',
            float(row['Mach']), short[row['model']], ' | '.join(values), number(row['roll_undershoot_deg']),
            number(row['beta_peak_deg']), '通过' if flag(row, 'pitch_decoupling_pass') else '未通过',
            '是' if flag(row, 'no_saturation') else '否'))
    lines += ['', r'| 策略 | $\mathrm{Ma}$ | 评价 | 升降舵增益裕度/dB | 副翼增益裕度/dB | 方向舵增益裕度/dB | 升降舵相位裕度/度 | 副翼相位裕度/度 | 方向舵相位裕度/度 |',
        '| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        values = [number(row[k]) for k in ('GM_e_dB', 'GM_a_dB', 'GM_r_dB', 'PM_e_deg', 'PM_a_deg', 'PM_r_deg')]
        lines.append('| %s | %g | %s | %s |' % ('$P_F^{R*}$' if row['strategy'] == keys[0] else '$P_M^{R*}$',
            float(row['Mach']), short[row['model']], ' | '.join(values)))
    for ma, _, _ in FLIGHTS:
        lines += ['', '![%g马赫俯仰、滚转与三气动输入](native_responses_Ma%s.png)' % (ma, format(ma, 'g').replace('.', 'p'))]
    lines += ['', '## 数据与复现口径', '',
        '逐工况完整指标、8维权重和反馈增益见 `native_replay_comparison.csv`；每项原生与代理的绝对/相对差异见 '
        '`surrogate_native_discrepancies.csv`。重整定使用继承权重作为热启动，并沿用第三章共同权重边界和确定性搜索预算；'
        '质量预算、几何与配平保持固定。所有比较图以300 DPI PNG和矢量PDF导出。', '',
        '按已确认的冻结硬件继承口径，六个外形的翼尾舵包容失败采样为0、继承机身超限采样各40、恶化采样为0；'
        '原记录保持 `containment.status=PASS` 与 `full_containment_status=FAIL`。', '',
        '合并采用%d份CSV/JSON共%d字节，各文件大小和SHA-256校验通过，流场文件留在服务器。' %
        (len(collection['transfers']), sum(t['size'] for t in collection['transfers']))]
    (ANALYSIS/'MA37B_RT_Morph_Knee_backsub_stage_b_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    vnote = validate_vnote([ANALYSIS/'MA37B_RT_Morph_Knee_backsub_stage_b_report.md',
                           PROJECT/'docs/ma37b_rt_morph_knee_backsubstitution.md'])
    save(ANALYSIS/'vnote_validation.json', vnote)
    save(ANALYSIS/'analysis_summary.json', dict(status='STAGE_B_COMPLETED', cases=60, model_groups=10,
        replay_rows=30, figures=len(figures), iteration_limit_cases=len(collection['iteration_limit_cases']),
        cfd_solver_runs=0, flow_files_downloaded=0, inherited_fuselage_failed_samples_per_geometry=40))
    return summary


def notes():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    state = read(ANALYSIS/'analysis_summary.json') if (ANALYSIS/'analysis_summary.json').exists() else {}
    (OUTPUT/'任务说明.txt').write_text(
        '采用任务：第三章PF/PM Knee独立原生回代，父级MA37B_RT_Morph_Knee_backsubstitution。\n'
        '入口：DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py。\n'
        '采用网格：12壁面，24份Pointwise体网格；Fluent24.1，3000步上限，800步后200步窗口1e-4。\n'
        '状态：'+json.dumps(state, ensure_ascii=False)+'\n'
        '来源：冻结x_b_star_rt.json提供固定机身、7775厚度、4000kg质量布置和reference_ld；采用策略JSON提供6外形和10组8维权重。\n'
        '结构继承：MA37B_RT_Base_Knee_Validation/Zero/structure/structure.bdf只读提供硬件，按控制体映射生成本次结构。\n'
        '原生结果：本次Sculptor→结构映射→CBAERO/FastPanel→Pointwise→远端Fluent→CSV/JSON收集→MATLAB回放。\n'
        'Stage B：本轮仅复用已完成的60例原生Fluent和6份原生质量；CSV/JSON收集→15/20秒三通道继承与重整定回放→最终报告。\n'
        '本地独立目录：'+str(ROOT)+'；'+str(FLUENT)+'。\n'
        '远端独立目录：'+REMOTE+'；3389 36例，6001/6002各12例。\n'
        'results_analysis：本次汇总、报告与验证；node_3389/6001/6002为收集时产生的轻量表格。\n', encoding='utf-8')
    (ANALYSIS/'文件说明.txt').write_text(
        'geometry_validation.json：6外形30表面拓扑及12区映射。\n'
        'G*_structure_validation.json：原生守恒质量kg、BASIC质心m、惯量kg m2、包容和硬件身份。\n'
        'structure_mass_properties.csv、mass_surrogate_comparison.csv：6外形原生质量和第三章代理差异。\n'
        'cbaero_model_coefficients.csv、reference_points.csv、cbaero_validation.json：10工况系数与参考攻角deg。\n'
        'stage_a_validation.json、structure_validation_summary.csv、pointwise_mesh_summary.csv：实际准备规模、结构包容分项和体网格摘要。\n'
        'remote_completion_summary.json：四worker正常结束、60例保存、运行/失败/未运行计数。\n'
        'pointwise_validation.json：24份体网格质量；node_split_manifest.json：60例完整组分配。\n'
        'remote_preflight.json、remote_launch_status.json、remote_status.json：节点预检、nohup启动和实时进度。\n'
        'iteration_limit_cases_by_node.csv：每个到达迭代上限的算例及确切节点和worker，空表仍保留表头。\n'
        'collection_summary.json、native_*coefficients.csv：校验后的CSV/JSON收集，60例和10模型组。\n'
        'chapter3_rt_morph_knee_backsub_summary.json及Stage-B报告：继承/重整定三通道原生回放。\n'
        'native_replay_comparison.csv：30条回放指标、8维权重和增益；surrogate_native_discrepancies.csv：逐项原生减代理差异。\n'
        'native_*comparison.png/pdf、native_responses_Ma*.png/pdf：300DPI对比图及矢量PDF，覆盖15/20秒俯仰、滚转与三气动输入。\n'
        'G*_Ma*_*_input*.csv：完整0.002秒时步的14状态轨迹；G*_Ma*_retuning.csv：8维权重候选及排序代价。\n'
        'matlab_verification.json：15/20s合成模型及MATLAB/MEX一致性自检。\n', encoding='utf-8')


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_mutually_exclusive_group(required=True)
    for flag, help_text in (('stage-a', '执行Sculptor、守恒结构、CBAERO/FastPanel及24份Pointwise网格'),
        ('deploy', '三节点预检、校验上传、nohup启动四worker并等待60秒验证'),
        ('status', '只读查询三节点进度及逐节点迭代上限算例'),
        ('collect', '仅收集CSV/JSON，验证60例与10模型组'),
        ('stage-b', '使用已完整收集的原生气动/质量回放继承及重整定控制'),
        ('verify', '运行MATLAB静态检查及合成模型15/20秒自检')):
        stages.add_argument('--'+flag, action='store_true', help=help_text)
    cli.add_argument('--run', action='store_true', help='执行所选阶段；--status始终只读查询，其他阶段省略时仅打印计划')
    cli.add_argument('--workers', type=int, choices=range(1, 9), default=4, metavar='1..8', help='本地CBAERO并发数，默认4')
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    adopted()
    if not args.run and not args.status:
        print(json.dumps(dict(geometries=6, operating_pairs=10, cases=60, meshes=24, node_cases=[36, 12, 12]), ensure_ascii=False))
        return 0
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    try:
        if args.status:
            status()
        elif args.verify:
            matlab('verify_rt_morph_backsub')
        elif args.stage_b:
            require(read(ANALYSIS/'collection_summary.json')['validated'], '原生结果尚未完整收集')
            validate_models(csv_rows(ANALYSIS/'native_model_coefficients.csv'), csv_rows(ANALYSIS/'native_coefficients.csv'),
                            read(FLUENT/'cases_manifest.json')['cases'])
            matlab('run_rt_morph_backsub')
            finish_stage_b()
        elif args.collect:
            collect()
        else:
            with isolated():
                if args.stage_a:
                    for stage, action in (('geometry', geometry), ('structure', mass),
                        ('cbaero', lambda: coefficients(args.workers)), ('pointwise', prepare_package)):
                        print('[Stage A] '+stage, flush=True)
                        action()
                        save(ANALYSIS/'analysis_summary.json', dict(stage=stage, status='PASS'))
                    matlab("rtmb_mass_comparison")
                    finish_stage_a()
                else:
                    deploy()
                    save(ANALYSIS/'analysis_summary.json', dict(status='STAGE_A_PASSED_FLUENT_RUNNING',
                        cases=60, geometries=6, meshes=24, workers=4, stage_b='READY_WAITING_REMOTE_COMPLETION'))
                    stage_a_report()
    except Exception as error:
        save(ANALYSIS/'analysis_summary.json', dict(status='FAILED', reason=str(error), error_type=type(error).__name__))
        raise
    finally:
        notes()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
