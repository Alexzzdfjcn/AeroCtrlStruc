"""Adopted_RT_Knee 隔离原生回代；默认干跑，--run 才执行阶段或远端操作。"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import inspect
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
import deploy_ma37b_rt_base_fluent_3nodes as deploy

PROJECT = HERE.parent
DATA = PROJECT.parent/'ModelDesign/Aerodynamic_calculation'
SOURCE_ROOT = DATA/'MA37B_RT_DOE_Base_61'
OPT = PROJECT/'output/MA37B_RT_Base_fixed_4d_optimization'
CANDIDATE = OPT/'results_analysis/x_b_star_rt_candidate.json'
ROOT = DATA/'MA37B_RT_Base_Knee_Validation'
FLUENT = DATA/'MA37B_RT_Base_Knee_Fluent_5Mach_6states'
OUTPUT = PROJECT/'output/MA37B_RT_Base_knee_backsubstitution'
REMOTE = '/home/panx/Documents/MA37B_RT_Base_Knee_Fluent_5Mach_6states'
FLUENT_BIN = '/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent'
NAME = 'MA37B_RT_Base_Knee'
COEFFICIENT_CSV = 'rt_knee_cbaero_model_coefficients.csv'
SCOPE = 'Ma0p6_1p4_4_8_12'
FLIGHTS = ((.6, 5., 1.), (1.4, 13., 1.), (4., 29., 1.), (8., 44., .89), (12., 52., .75))


def local_modules():
    global p, package
    import ma37b_rt_base_aero_pipeline as p
    import ma37b_rt_fluent_package as package


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def candidate():
    value = read(CANDIDATE)
    require(value['strategy'] == 'Adopted_RT_Knee', '候选名称不符')
    require(list(value['x_g_star_mm'].values()) == [-529.2413116911972, 11.28417323822065, -299.6594620526876], '候选几何变化')
    require(value['x_s0_mm'] == [7, 7, 7, 5] and value['x_w_R_star'] ==
            dict(nonstructural_mass_kg=4000, basic_xyz_m=[8.55, 0, 0]), '硬件口径不符')
    require([c['Mach'] for c in value['control']['controllers']] == [v[0] for v in FLIGHTS], '五工况控制器不完整')
    return value


class KneeShapes(list):
    def __getitem__(self, index):
        # 原提取器按构型编号取值；单候选保留原始编号61。
        return super().__getitem__(0 if index == 61 else index)


def shapes(delta=False):
    values = candidate()['x_g_star_mm']
    names = re.findall(r'(?m)^\t([A-Za-z_]\w*)\s*$', p.base.read_text(p.base.only_file(p.SOURCE, '.vol')))
    result = KneeShapes()
    for variant, de, da, dr in (p.VARIANTS if delta else (('Zero', 0., 0., 0.),)):
        folder = ROOT/('Delta' if delta else 'Zero')/variant if delta else ROOT/'Zero'
        name = NAME + ('_'+variant if delta else '')
        groups = p.base.group_values({}, values, names, de, da)
        groups.update(L_rudder_deg=dr, R_rudder_deg=dr)
        require(set(groups) == set(names), 'Sculptor控制组不完整')
        result.append(dict(id=61, name=name, folder=folder, variant=variant,
            parameters=tuple(values[c] for c in p.base.BODY_COLUMNS), values=groups,
            msh=folder/(name+'.msh'), cas=folder/(name+'.cas'), delta_e=de, delta_a=da, delta_r=dr))
    return result


def mass_state(shape=None):
    state = read(ROOT/'Zero/structure/results_analysis/mass_properties.json')
    require(state['status'] == 'PASS' and state['shape_id'] == 61, '实算结构未通过核验')
    return dict(bare_mass_kg=state['mass_kg'], nonstructural_mass_kg=4000., total_mass_kg=state['mass_kg']+4000.,
                cg_basic_m=state['cg_m'], inertia_cg_kg_m2=state['inertia_cg_components_kg_m2'])


def specialize(function, replacements):
    """只适配原批处理的固定规模/命名，保留原生成和数值校验逻辑。"""
    source = inspect.getsource(function)
    for old, new in replacements:
        require(old in source, '复用接口已变化：'+old)
        source = source.replace(old, new)
    namespace = dict(function.__globals__)
    exec(compile(source, function.__code__.co_filename, 'exec'), namespace)
    return namespace[function.__name__]


def split_manifest(cases):
    require(len(cases) == 30 and len({c['case_id'] for c in cases}) == 30, '须有30个独立工况')
    workers = [dict(worker=i, nproc=64, case_ids=[c['case_id'] for c in cases[i::3]]) for i in range(3)]
    for w in workers:
        require(len(w['case_ids']) == 10, '每worker须为10例')
        require(all(sum(c['mach'] == ma and c['case_id'] in w['case_ids'] for c in cases) == 2
                    for ma, _, _ in FLIGHTS), '每worker每Ma须为2例')
    return dict(nodes={'3389': dict(geometry_ids=[61], cases=30, meshes=sorted({c['mesh'] for c in cases}),
        workers=workers, fluent_bin=FLUENT_BIN, remote_root=REMOTE, reserve_cores=16)})


@contextmanager
def isolated():
    original_config = p.config
    patch = dict(ROOT=ROOT, DELTA=ROOT/'Delta', FAST=ROOT/'FastPanel', FLUENT=FLUENT,
                 FIT=(), VALIDATION=(61,), shapes=shapes, mass_state=mass_state)
    patch['config'] = lambda: dict(original_config(), root=str(ROOT))
    old = {k: getattr(p, k) for k in patch}
    old_build, old_split, old_runner = package.build_plan, package.split_manifest, package.portable_runner
    try:
        for k, v in patch.items():
            setattr(p, k, v)
        package.build_plan = specialize(old_build, [('len(cases)!=480', 'len(cases)!=30'),
            ('len(geometries)!=64', 'len(geometries)!=4'), ('480例/64网格', '30例/4网格')])
        package.split_manifest = split_manifest
        def runner():
            source = old_runner()
            old_parent = 'Path(f"'+ROOT.name+'_{case[\'geometry_id\']}")'
            require(old_parent in source, '便携runner网格目录接口已变化')
            return source.replace(old_parent, 'Path("'+NAME+'")')
        package.portable_runner = runner
        yield
    finally:
        for k, v in old.items():
            setattr(p, k, v)
        package.build_plan, package.split_manifest, package.portable_runner = old_build, old_split, old_runner


def geometry():
    ROOT.mkdir(parents=True, exist_ok=True)
    for s in [*shapes(), *shapes(True)]:
        log = s['folder']/(s['name']+'.log')
        if log.is_file() and not s['cas'].exists():
            text = log.read_text(encoding='utf-8', errors='replace')
            if 'License Error:' in text and 'Communications error with license server (-17)' in text:
                archived = log.with_suffix('.license_failure.log')
                require(not archived.exists(), '已有许可证失败日志，先核对恢复状态：'+str(archived))
                log.rename(archived)
    p.prepare_geometry(False)
    p.prepare_geometry(True)
    for s in [*shapes(), *shapes(True)]:
        require(p.native.mesh_signature(s['msh'])[:2] == (7407, 14810), '表面拓扑规模不符')
    save(ROOT/'results_analysis/geometry_summary.json', dict(status='PASS', surfaces=5, nodes=7407, triangles=14810))


def structure_identity(source, target):
    from pyNastran.bdf.bdf import read_bdf
    a, b = [read_bdf(str(f), xref=False, validate=True, debug=False) for f in (source, target)]
    checks = dict(GRID=set(a.nodes) == set(b.nodes), EID=set(a.elements) == set(b.elements))
    checks['PID_connectivity'] = checks['EID'] and all(
        (e.type, e.Pid(), e.node_ids) == (b.elements[i].type, b.elements[i].Pid(), b.elements[i].node_ids)
        for i, e in a.elements.items())
    for name in ('materials', 'properties', 'rigid_elements'):
        aa, bb = getattr(a, name), getattr(b, name)
        checks[name] = set(aa) == set(bb) and all(str(aa[k]) == str(bb[k]) for k in aa)
    checks['MPC'] = str(a.mpcs) == str(b.mpcs) and str(a.mpcadds) == str(b.mpcadds)
    require(all(checks.values()), '结构身份核验失败：'+str(checks))
    return dict(status='PASS', checks=checks, grids=len(a.nodes), elements=len(a.elements),
                properties=len(a.properties), materials=len(a.materials), rigid_elements=len(a.rigid_elements))


def mass():
    from ma37b_body_structure import prepare_body_mass
    cfg = dict(p.config(), root=str(SOURCE_ROOT))
    state = prepare_body_mass(shapes()[0], cfg)
    identity = structure_identity(state['source_bdf'], state['bdf'])
    save(ROOT/'results_analysis/structure_identity.json', identity)
    s = mass_state()
    row = dict(shape_id=61, **candidate()['x_g_star_mm'],
        **{k: s[k] for k in ('bare_mass_kg', 'nonstructural_mass_kg', 'total_mass_kg')},
        **dict(zip(('cg_x_m', 'cg_y_m', 'cg_z_m'), s['cg_basic_m'])),
        **dict(zip(('Ixx_kg_m2', 'Iyy_kg_m2', 'Izz_kg_m2', 'Ixy_kg_m2', 'Ixz_kg_m2', 'Iyz_kg_m2'), s['inertia_cg_kg_m2'])))
    p.write_csv(ROOT/'results_analysis/structure_mass_properties.csv', [row])


def cbaero(workers, timeout):
    p.prepare_cbaero(False)
    p.run_cbaero(ROOT, workers, timeout)
    p.extract_zero()
    p.prepare_cbaero(True)
    p.run_cbaero(ROOT/'Delta', workers, timeout)


def fastpanel(workers, timeout):
    p.prepare_fastpanel()
    p.run_cbaero(ROOT/'FastPanel', workers, timeout)


def coefficients():
    finish = specialize(p.finish_coefficients, [('len(result)!=305', 'len(result)!=5'),
        ('应为305组模型系数', '应为5组模型系数'), ('rt_base_61_cbaero_model_coefficients.csv', COEFFICIENT_CSV)])
    rows = finish()
    count = sum(len(read(r/'projects_manifest.json')) for r in (ROOT, ROOT/'Delta', ROOT/'FastPanel'))
    require(count == 26, '原生项目须为26项')
    return rows


def fluent_package():
    prepare = specialize(package.prepare, [('cases=480,meshes=64', 'cases=30,meshes=4'),
        ('pointwise_passed=64,prepared_journals=480', 'pointwise_passed=4,prepared_journals=30')])
    prepare(True)
    plan = upload_plan()
    save(FLUENT/'results_analysis/package_summary.json', dict(status='LOCAL_INPUTS_CHECKED',
        cases=30, meshes=4, journals=30, workers=[10, 10, 10], nproc=[64, 64, 64], files=len(plan)))


def upload_plan():
    plan = specialize(deploy.deployment_plan, [('len(meshes)!=64', 'len(meshes)!=4')])(FLUENT)
    require(set(plan) == {'3389'}, '仅允许3389节点')
    expected = split_manifest(plan['3389']['manifest']['cases'])['nodes']['3389']
    require(plan['3389']['spec'] == expected, '3389配置须为固定目录、3×64核及每Ma均衡10例队列')
    return ['cases_manifest.json', *plan['3389']['files']]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def remote_python(client, code):
    return deploy.execute(client, '/usr/bin/python3 -c '+shlex.quote(code))


def server_connection():
    import paramiko
    password = os.environ.pop('MA37B_SSH_PASSWORD', None)
    require(bool(password), '单次子进程环境变量MA37B_SSH_PASSWORD未设置')
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect('10.181.116.53', port=3389, username='panx', password=password,
                       look_for_keys=False, allow_agent=False, timeout=30)
    except Exception:
        client.close()
        raise
    return client


def server_upload(client):
    files = upload_plan()
    # 任何写入前核对空目录，防止覆盖已启动的独立计算。
    with client.open_sftp() as sftp:
        try:
            entries = sftp.listdir(REMOTE)
        except FileNotFoundError:
            entries = []
        require(not entries, '远端目标非空，停止上传以防覆盖')
    commands = dict(hostname='hostname', nproc='nproc', uptime='uptime', disk='df -h /home/panx/Documents',
        python='/usr/bin/python3 --version', fluent='test -x '+FLUENT_BIN+' && ls -l '+FLUENT_BIN,
        processes="ps -eo pid,ppid,pcpu,args --sort=-pcpu | head -45", cpu='head -1 /proc/stat')
    environment = {k: deploy.execute(client, v).strip() for k, v in commands.items()}
    save(OUTPUT/'results_analysis/server_environment.json', environment)
    with client.open_sftp() as sftp:
        deploy.mkdirs(sftp, REMOTE+'/results_analysis')
        for i, relative in enumerate(files, 1):
            target = REMOTE+'/'+relative
            deploy.mkdirs(sftp, str(Path(target).parent).replace('\\', '/'))
            sftp.put(str(FLUENT/relative), target)
            print('[上传 %d/%d] %s' % (i, len(files), relative), flush=True)
    hashes = {v: sha(FLUENT/v) for v in read(FLUENT/'node_split_manifest.json')['nodes']['3389']['meshes']}
    check_code = ('from pathlib import Path;import hashlib,json;r=Path('+repr(REMOTE)+');'
        'files='+repr(files)+';print(json.dumps({"count":sum(1 for f in files if (r/f).is_file()),'
        '"total_files":sum(1 for f in r.rglob("*") if f.is_file()),'
        '"hashes":{f:hashlib.sha256((r/f).read_bytes()).hexdigest() for f in '+repr(list(hashes))+'}}))')
    verified = json.loads(remote_python(client, check_code))
    require(verified['count'] == verified['total_files'] == len(files) and verified['hashes'] == hashes, '远端文件数/网格SHA不一致')
    output = deploy.execute(client, 'cd '+shlex.quote(REMOTE)+' && /usr/bin/python3 run_fluent_batch.py --all-mach --check')
    (OUTPUT/'results_analysis/remote_check.log').write_text(output, encoding='utf-8')
    with client.open_sftp() as sftp:
        for name in ('server_environment.json', 'remote_check.log'):
            sftp.put(str(OUTPUT/'results_analysis'/name), REMOTE+'/results_analysis/'+name)
    save(OUTPUT/'results_analysis/server_upload.json', dict(status='VERIFIED', files=verified['count'], meshes=4, remote=REMOTE))


def server_launch(client):
    flags = ['nohup', '/usr/bin/python3', '-u', 'watch_and_launch_fluent.py', '--node', '3389',
        '--threshold', '50.0', '--interval', '20', '--sample-sec', '10', '--stagger-sec', '90',
        '--reserve-cores', '16', '--consecutive', '2']
    code = ('import subprocess,json;from pathlib import Path;r=Path('+repr(REMOTE)+');'
        'f=open(r/"results_analysis/watchdog_3389.log","ab");'
        'p=subprocess.Popen('+repr(flags)+',cwd=str(r),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,'
        'start_new_session=True,close_fds=True);print(json.dumps({"nohup_pid":p.pid,"command":'+repr(flags)+'}))')
    require(read(OUTPUT/'results_analysis/server_upload.json')['status'] == 'VERIFIED', '须先通过上传校验')
    result = json.loads(remote_python(client, code))
    result['status'] = 'WATCHDOG_STARTED'
    save(OUTPUT/'results_analysis/server_launch.json', result)


def server_status(client):
    code = '''from pathlib import Path
import json,subprocess
r=Path(REMOTE_VALUE)
states={p.name:json.loads(p.read_text()) for p in (r/'results_analysis').glob('*.json') if p.name.startswith(('watchdog_','worker_'))}
processes=subprocess.check_output(['ps','-eo','pid,ppid,pcpu,args','--forest'],text=True)
rows=[s.split(None,3) for s in processes.splitlines() if s.split() and s.split()[0].isdigit()]
pids={v.get('watchdog_pid') for v in states.values()}|{w['pid'] for v in states.values() for w in v.get('workers',[])}
previous=set()
while previous!=pids:
    previous=set(pids)
    pids.update(int(s[0]) for s in rows if int(s[1]) in pids)
processes='\\n'.join(' '.join(s) for s in rows if int(s[0]) in pids)
tails={}
for pattern in ('fluent.log','*.trn','worker_3389_*.log'):
    for p in list(r.rglob(pattern))[:8]:
        tails[str(p.relative_to(r))]=subprocess.check_output(['tail','-c','6500',str(p)],text=True,errors='replace')
print(json.dumps(dict(states=states,processes=processes,tails=tails)))
'''.replace('REMOTE_VALUE', repr(REMOTE))
    status = json.loads(remote_python(client, code))
    previous = read(OUTPUT/'results_analysis/server_launch.json')
    wd = status['states'].get('watchdog_3389.json', {})
    status['status'] = wd.get('status', 'WATCHDOG_STATE_PENDING')
    status['launch'] = previous.get('launch', {k: v for k, v in previous.items() if k in ('nohup_pid', 'command')})
    save(OUTPUT/'results_analysis/server_launch.json', status)
    notes(status['status'])
    with client.open_sftp() as sftp:
        sftp.put(str(FLUENT/'任务说明.txt'), REMOTE+'/任务说明.txt')
        sftp.put(str(OUTPUT/'results_analysis/server_launch.json'), REMOTE+'/results_analysis/server_launch.json')
    return status


def validate_stage_b(rows, cases):
    expected = {c['case_id']: c for c in cases}
    require(len(rows) == 30 and len({r['case_id'] for r in rows}) == 30 and
            {r['case_id'] for r in rows} == set(expected), 'Fluent导入须完整30例且无重复')
    for r in rows:
        c = expected[r['case_id']]
        require(r['state'] == c['state'] and r['status'] in deploy.SAVED, 'Fluent状态尚未保存或状态失配')
        for key in ('geometry_id', 'mach', 'height_km', 'alpha_deg', 'beta_deg', 'delta_e_deg', 'delta_a_deg',
                    'delta_r_deg', 'q_pa', 'sref_m2', 'cref_m', 'bref_m', 'mass_kg', 'load_factor',
                    'lhead_mm', 'hbody_mm', 'wbody_mm', 'alpha_ref_deg'):
            require(math.isclose(float(r[key]), float(c[key]), rel_tol=1e-9, abs_tol=1e-12), 'Fluent物理输入失配：'+key)
        for axis, coordinate in zip('XYZ', c['moment_origin_basic_m']):
            require(math.isclose(float(r['moment_ref_'+axis+'_BASIC_m']), coordinate, rel_tol=1e-9, abs_tol=1e-12), 'Fluent裸质心参考点失配')
        force = c['q_pa']*c['sref_m2']
        scales = [force]*3+[force*c['bref_m'], force*c['cref_m'], force*c['bref_m']]
        for comp, load, scale in zip(deploy.COMPONENTS, deploy.LOADS, scales):
            v, f = float(r[comp]), float(r[load])
            require(math.isfinite(v) and math.isfinite(f) and math.isclose(v, f/scale, rel_tol=1e-9, abs_tol=1e-12), 'Fluent系数/载荷失配')
    return True


def validate_models(models, rows, cases):
    validate_stage_b(rows, cases)
    require(len(models) == 5 and {float(m['mach']) for m in models} == {v[0] for v in FLIGHTS}, '模型表须完整五Ma')
    for m in models:
        ma = float(m['mach'])
        group = {r['state']: r for r in rows if float(r['mach']) == ma}
        ref = group['REF']
        require(str(m['complete_six_states']).lower() == 'true', '六状态未完整')
        require(len({deploy.base_profile(r['solver_profile']) for r in group.values()}) == 1, '六状态物理求解配置不一致')
        for field in ('geometry_id', 'lhead_mm', 'hbody_mm', 'wbody_mm', 'alpha_ref_deg', 'mass_kg', 'load_factor', 'height_km'):
            require(math.isclose(float(m[field]), float(ref[field]), rel_tol=1e-9, abs_tol=1e-12), '模型表参考信息失配：'+field)
        for state in deploy.REQUIRED_STATES:
            require(m[state+'_status'] == group[state]['status'], '模型表状态失配')
        for comp in ('CX', 'CZ', 'Cm'):
            require(math.isclose(float(m[comp+'0']), float(ref[comp]), rel_tol=1e-12, abs_tol=1e-12), '基准系数失配')
        for state, (angle, kind, comps) in deploy.DERIVATIVES.items():
            moved = group[state]
            span = math.radians(float(moved[angle])-float(ref[angle]))
            require(span > 0, '六状态扰动幅度无效')
            for comp in comps:
                value = float(m[comp+'_'+kind+'_per_rad'])
                expected = (float(moved[comp])-float(ref[comp]))/span
                require(math.isfinite(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12), 'Fluent差分系数失配')
    return True


def server_extract(client):
    deploy.execute(client, 'cd '+shlex.quote(REMOTE)+' && /usr/bin/python3 run_fluent_batch.py --all-mach --extract-only')
    destination = FLUENT/'results_analysis'
    with client.open_sftp() as sftp:
        for name in sftp.listdir(REMOTE+'/results_analysis'):
            if name.endswith(('.csv', '.json')) and name.startswith((FLUENT.name, 'fluent_', 'worker_', 'watchdog_')):
                sftp.get(REMOTE+'/results_analysis/'+name, str(destination/name))
    with (destination/(FLUENT.name+'_'+SCOPE+'_coefficients.csv')).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    model_file = destination/(FLUENT.name+'_'+SCOPE+'_model_coefficients.csv')
    require(model_file.is_file(), '缺少原生Fluent模型系数表')
    with model_file.open(encoding='utf-8-sig', newline='') as stream:
        models = list(csv.DictReader(stream))
    validate_models(models, rows, read(FLUENT/'cases_manifest.json')['cases'])
    save(destination/'stage_b_import.json', dict(status='VALIDATED', cases=30, model_groups=5, model_sha256=sha(model_file)))


def matlab(stage):
    subprocess.run(['matlab', '-logfile', str(OUTPUT/'results_analysis'/(stage+'_matlab.log')), '-batch', "addpath('"+str(PROJECT/'matlab/rt_base_opt').replace('\\', '/')+
                    "');rt_backsubstitution_eval('"+stage+"');"], cwd=PROJECT, check=True)


def notes(server='NOT_UPLOADED'):
    geometry_path = ROOT/'results_analysis/geometry_summary.json'
    surface_count = read(geometry_path)['surfaces'] if geometry_path.is_file() else 0
    coefficients_path = ROOT/'results_analysis'/COEFFICIENT_CSV
    stage_a_path = OUTPUT/'results_analysis/stage_a_summary.json'
    stage_a = read(stage_a_path)['status'] if stage_a_path.is_file() else 'PENDING'
    stage_state = ('本次状态：已验收表面%d/5；26项原生系数提取%s；阶段A评价%s；远端%s。\n' %
        (surface_count, '完成' if coefficients_path.is_file() else '待完成', stage_a, server))
    text = ('最终采用任务：MA37B_RT_Base_Knee独立回代，构型61，12区7407节点/14810三角面。\n'
        +stage_state+
        '入口：DOE_Calcu_process/run_ma37b_rt_knee_backsubstitution.py；显式--run执行。\n'
        '硬件：[7,7,7,5]mm；非结构质量4000kg，BASIC[8.55,0,0]m。\n'
        '工况：Ma0.6/1.4/4/8/12，5/13/29/44/52km，nz=1/1/1/0.89/0.75。\n'
        '结构来源：MA37B_RT_DOE_Base_61_0/structure/structure.bdf；继承身份，按三次控制体映射重新积分。\n'
        '几何来源：sculptor/MA37B_Base_New_RudderTwist；本次在隔离工作副本生成5套表面。\n'
        '模型来源：MA37B_RT_Base_fixed_4d_optimization；只读117UK、Stage-1固定融合及既有控制器。\n'
        '验证目录：Zero为5项CBAERO及实算结构；Delta为20项舵偏CBAERO；FastPanel为Ma0.6侧滑项目。\n'
        'Fluent包：4份Pointwise 10mm T-Rex网格，12壁面，远场500000/100000mm，30例6状态。\n'
        '远端：'+REMOTE+'；3389，3×64核，各10例且每Ma2例；预留16核；状态：'+server+'。\n'
        'Fluent：min_iterations=800，max=3000，window=200，tol=1e-4；未收敛/发散自动FMG关闭重试一次。\n'
        '研究报告：output/MA37B_RT_Base_knee_backsubstitution/results_analysis/stage_a_backsubstitution_report.md。\n'
        'results_analysis存放本目录实际表格、日志、检查摘要；其他历史任务本次不参与写入。\n')
    for root in (ROOT, FLUENT, OUTPUT):
        root.mkdir(parents=True, exist_ok=True)
        (root/'任务说明.txt').write_text(text, encoding='utf-8')
        analysis = root/'results_analysis'
        analysis.mkdir(exist_ok=True)
        (analysis/'文件说明.txt').write_text('本目录保存本任务实算结果、工况与质量表、原生完整性或网格核验、阶段报告与服务器状态；质量kg，BASIC坐标m，惯量kg m2，角度deg，导数每rad。\n', encoding='utf-8')
    descriptions = {
        ROOT/'results_analysis': {
            'structure_mass_properties.csv': '61号裸结构质量kg、BASIC质心m及惯量kg m2；含4000kg预算和几何mm。',
            'structure_identity.json': '源零号与映射BDF的节点、单元、属性、材料、MPC及刚性连接身份核验。',
            'reference_points.json': '五Ma按实算总质量确定的参考攻角deg、动压Pa、裸质心m及参考尺度。',
            COEFFICIENT_CSV: '五工况完整原生系数字段，与61构型原表同101列；建模21项每工况共105项，导数每rad。',
            'cbaero_conditions.csv': 'Zero原生工况、总质量kg、裸质心m、载荷因子及参考攻角deg。',
            'analysis_summary.json': '原生项目完成状态及必要检查汇总。'},
        ROOT/'Delta/results_analysis': {'analysis_summary.json': '20个舵偏CBAERO项目的完成状态与原生记录。',
            'cbaero_conditions.csv': '四舵偏、五Ma的实际输入与零舵偏参考攻角，deg/Pa/kg/m。'},
        ROOT/'FastPanel/results_analysis': {'analysis_summary.json': 'Ma0.6侧滑零位和正5deg项目原生检查。',
            'wake_remapping.json': '尾迹和Kutta边映射结果，距离m。',
            'coefficient_use_summary.json': '侧力、滚转与偏航侧滑增量采用范围及纵向/Trefftz诊断。'},
        FLUENT/'results_analysis': {'fluent_conditions.csv': '30例六状态清单；Ma、deg、Pa、kg、BASIC力矩参考点m。',
            'mesh_summary.json': '四套12壁面T-Rex网格质量及正最小体积mm3；Pointwise日志为原生证据。',
            'package_summary.json': '4网格、30Journal与3×64核均衡分队列的本地检查。',
            'stage_b_import.json': '30例物理输入、保存状态与105项原生Fluent差分导入核验。'},
        OUTPUT/'results_analysis': {'stage_a_backsubstitution_report.md': '阶段A研究报告，实算结构与固定融合气动及锁定增益回放。',
            'stage_a_117_comparison.csv': '12项结构/参考尺度与105项气动UK预测、回代、绝对和相对误差。',
            'stage_a_static.csv': '逐Ma静态配平、升阻比、静裕度及升力残差。',
            'stage_a_closed_loop.csv': '15s三通道俯仰/滚转品质、侧滑、舵限、三回路裕度与判据。',
            'stage_a_trajectories.csv': '两试验轨迹，时间s、状态rad/rad每秒、舵偏rad。',
            'stage_a_replay.mat': '回代模型、静态结果及锁定控制器，供MATLAB独立读取。',
            'stage_a_summary.json': '阶段A完整评价与逐工况指标。',
            'analysis_summary.json': '本轮本机实算、远端启动及最终检查汇总。',
            'server_environment.json': '3389主机、CPU、磁盘、Python和Fluent环境预检。',
            'server_upload.json': '40输入文件与四网格SHA-256验证状态。',
            'remote_check.log': '远端30例--check的实际输出。',
            'server_launch.json': 'watchdog、三worker、所属进程树与原生日志尾部。',
            'matlab_checkcode.json': 'rt_base_opt全目录静态扫描。',
            'matlab_verification.json': '既有verify_rt_base_fixed_opt检查及误差。',
            'credential_audit.json': '本仓库及新Knee目录的凭据明文扫描。',
            'x_b_star_rt.json': '阶段B原生Fluent与同规则重整定通过后的冻结交接。'}}
    for folder, products in descriptions.items():
        if folder.is_dir():
            lines = [name+'：'+description for name, description in products.items() if (folder/name).is_file()]
            (folder/'文件说明.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('geometry', 'mass', 'cbaero', 'fastpanel', 'coefficients', 'fluent-package',
        'stage-a', 'server-upload', 'server-launch', 'server-status', 'server-extract', 'stage-b', 'all-local', 'check'))
    cli.add_argument('--run', action='store_true', help='执行所选阶段；省略时仅核对候选与打印计划')
    cli.add_argument('--workers', type=int, default=4, help='本机CBAERO独立项目并发数，1至8，默认4')
    cli.add_argument('--timeout', type=float, default=3600., help='单个CBAERO/FastPanel项目超时秒数，正数，默认3600')
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not 1 <= args.workers <= 8 or not math.isfinite(args.timeout) or args.timeout <= 0:
        cli.error('--workers须为1至8；--timeout须为有限正数')
    candidate()
    if not args.run or args.stage == 'check':
        print(json.dumps(dict(status='CHECKED', stage=args.stage, candidate='Adopted_RT_Knee', geometry_id=61,
            outputs=list(map(str, (ROOT, FLUENT, OUTPUT))), external_operations=False), ensure_ascii=False))
        return 0
    notes(read(OUTPUT/'results_analysis/server_launch.json')['status'] if (OUTPUT/'results_analysis/server_launch.json').exists() else 'NOT_UPLOADED')
    if args.stage.startswith('server-'):
        client = server_connection()
        try:
            {'server-upload': server_upload, 'server-launch': server_launch, 'server-status': server_status,
             'server-extract': server_extract}[args.stage](client)
        finally:
            client.close()
        return 0
    local_modules()
    with isolated():
        steps = dict(geometry=geometry, mass=mass, cbaero=lambda: cbaero(args.workers, args.timeout),
            fastpanel=lambda: fastpanel(args.workers, args.timeout), coefficients=coefficients,
            **{'fluent-package': fluent_package, 'stage-b': lambda: matlab('stage_b')})
        if args.stage in ('stage-a', 'all-local'):
            for name in ('geometry', 'mass', 'cbaero', 'fastpanel', 'coefficients'):
                steps[name]()
            matlab('stage_a')
            if args.stage == 'all-local':
                fluent_package()
        else:
            steps[args.stage]()
    notes(read(OUTPUT/'results_analysis/server_launch.json')['status'] if (OUTPUT/'results_analysis/server_launch.json').exists() else 'NOT_UPLOADED')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        save(OUTPUT/'results_analysis/execution_failure.json', dict(status='FAILED',
            stage=sys.argv[1] if len(sys.argv)>1 else '', error_type=type(error).__name__, reason=str(error)))
        raise
