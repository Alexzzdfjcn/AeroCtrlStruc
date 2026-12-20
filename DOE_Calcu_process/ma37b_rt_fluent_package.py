"""12壁面、六状态Fluent包与Pointwise网格；不启动Fluent。"""
import ast
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

_HERE=Path(__file__).resolve().parent
_PROJECT=_HERE.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0,str(_PROJECT))
if __package__:
    from . import ma37b_rt_base_aero_pipeline as p
    from . import prepare_ma37b_fluent_meshes as mesher
else:
    if str(_HERE) not in sys.path:
        sys.path.insert(0,str(_HERE))
    import ma37b_rt_base_aero_pipeline as p
    import prepare_ma37b_fluent_meshes as mesher
from Nastran.rt_common.cluster import get_node_spec

STATES=(('REF','Zero',0.,0.,0.,0.,0.),('ALPHA_p5','Zero',5.,0.,0.,0.,0.),
        ('BETA_p5','Zero',0.,5.,0.,0.,0.),('DE_p15','De_p15',0.,0.,15.,0.,0.),
        ('DA_p10','Da_p10',0.,0.,0.,10.,0.),('DR_p15','Dr_p15',0.,0.,0.,0.,15.))
REMOTE=get_node_spec('6002')['remote_roots']['fluent_base']


def split_manifest(cases):
    # 动态均衡方案：按完整(构型, Ma)六状态组跨三节点配平收尾时间；6001保持1×36核避让同机用户。
    groups={'6002':{(0,m) for m in (0.6,1.4,4.,8.,12.)}|{(26,m) for m in (0.6,1.4,4.,8.,12.)}
                    |{(32,m) for m in (0.6,1.4,4.,8.,12.)}|{(58,0.6),(58,1.4),(36,8.)},
            '6001':{(40,m) for m in (0.6,1.4,4.,8.,12.)}|{(19,m) for m in (0.6,1.4,4.,8.,12.)}
                    |{(44,m) for m in (0.6,1.4,4.,8.,12.)}|{(58,4.),(58,8.),(58,12.)}
                    |{(36,0.6),(36,1.4)}}
    used=groups['6002']|groups['6001']
    groups['3389']={(c['geometry_id'],c['mach']) for c in cases}-used
    worker_cfg={'6002':(1,64),'6001':(1,36),'3389':(3,64)}
    nodes={}
    for node in ('6002','6001','3389'):
        selected=[c for c in cases if (c['geometry_id'],c['mach']) in groups[node]]
        n,nproc=worker_cfg[node]
        if node=='3389':
            base=[c for c in selected if c['geometry_id']!=36]
            extra=[c for c in selected if c['geometry_id']==36]
            queues=[[c['case_id'] for c in base[i::n]] for i in range(n)]
            # 新增shape_36(Ma 4/12)仅补入剩余较少的worker 1/2，避免继续堆积worker 0。
            queues[1].extend(c['case_id'] for c in extra[:4]+extra[6:9])
            queues[2].extend(c['case_id'] for c in extra[4:6]+extra[9:])
        else:
            queues=[[c['case_id'] for c in selected[i::n]] for i in range(n)]
        gids=list(dict.fromkeys(c['geometry_id'] for c in selected))
        node_spec=get_node_spec(node)
        nodes[node]=dict(geometry_ids=gids,cases=len(selected),meshes=sorted({c['mesh'] for c in selected}),
            workers=[dict(worker=i,case_ids=queues[i],nproc=nproc) for i in range(n)],
            fluent_bin=node_spec['fluent_bin'],
            remote_root=node_spec['remote_roots']['fluent_base'])
    assigned=[cid for spec in nodes.values() for w in spec['workers'] for cid in w['case_ids']]
    if len(assigned)!=len(cases) or set(assigned)!={c['case_id'] for c in cases}:
        raise ValueError('三节点工况分配有重复或遗漏')
    return dict(nodes=nodes)


def build_plan(points):
    zeros={s['id']:s for s in p.shapes()}
    delta={(s['id'],s['variant']):s for s in p.shapes(True)}
    geometries=[];cases=[]
    for sid in (*p.FIT,*p.VALIDATION):
        source={'Zero':zeros[sid],**{v:delta[sid,v] for v in ('De_p15','Da_p10','Dr_p15')}}
        for variant,s in source.items():
            geometries.append(dict(geometry_id=sid,variant=variant,source_cas=str(s['cas']),
                mesh='%s/%s/%s_external.cas'%(zeros[sid]['name'],variant,zeros[sid]['name'])))
        for point in sorted((q for q in points if q['shape_id']==sid),key=lambda q:q['mach']):
            atm=p.atmosphere(point['height_km']*1000.)
            for state,variant,daoa,beta,de,da,dr in STATES:
                alpha=point['alpha_ref_deg']+daoa
                a,b=map(math.radians,(alpha,beta))
                cases.append(dict(index=len(cases)+1,
                    case_id='MA37B_Fluent_%d_Ma%s_%s'%(sid,format(point['mach'],'g').replace('.','p'),state),
                    geometry_id=sid,state=state,sample_use='拟合' if sid in p.FIT else '独立验证',stage='完整计算',
                    mesh=next(g['mesh'] for g in geometries if g['geometry_id']==sid and g['variant']==variant),
                    flow_type='subsonic' if point['mach']<1 else ('supersonic' if point['mach']<4 else 'hypersonic'),
                    **dict(zip(('lhead_mm','hbody_mm','wbody_mm'),zeros[sid]['parameters'])),
                    mach=point['mach'],height_km=point['height_km'],load_factor=point['load_factor'],
                    alpha_ref_deg=point['alpha_ref_deg'],alpha_deg=alpha,delta_alpha_deg=daoa,beta_deg=beta,
                    delta_e_deg=de,delta_a_deg=da,delta_r_deg=dr,left_aileron_deg=da,right_aileron_deg=-da,
                    temperature_k=atm['temperature_k'],pressure_pa=atm['pressure_pa'],density_kg_m3=atm['density_kg_m3'],
                    sound_speed_m_s=atm['speed_of_sound_m_s'],velocity_m_s=point['mach']*atm['speed_of_sound_m_s'],
                    q_pa=point['q_pa'],sref_m2=point['sref'],cref_m=point['cref'],bref_m=point['bref'],
                    mass_kg=point['total_mass_kg'],bare_mass_kg=point['bare_mass_kg'],nonstructural_mass_kg=p.NONSTRUCTURAL,
                    total_mass_kg=point['total_mass_kg'],moment_origin_basic_m=point['cg_basic_m'],
                    flow_direction_basic=[math.cos(a)*math.cos(b),-math.sin(b),math.sin(a)*math.cos(b)]))
    if len(cases)!=480 or len(geometries)!=64:
        raise ValueError('Fluent包须为480例/64网格')
    return cases,geometries


def geometry_plan():
    zeros={s['id']:s for s in p.shapes()}
    delta={(s['id'],s['variant']):s for s in p.shapes(True)}
    return [dict(geometry_id=sid,variant=variant,
        source_cas=str((zeros[sid] if variant=='Zero' else delta[sid,variant])['cas']),
        mesh='%s/%s/%s_external.cas'%(zeros[sid]['name'],variant,zeros[sid]['name']))
        for sid in (*p.FIT,*p.VALIDATION) for variant in ('Zero','De_p15','Da_p10','Dr_p15')]


def portable_runner():
    text=(p.HERE/'ma37b_fluent_multimach.py').read_text(encoding='utf-8')
    text=text.replace('PROJECT = "MA37B_Base_New_Fluent_5Mach_5states"','PROJECT = "'+p.FLUENT.name+'"')
    text=text.replace('MA37B_DOE_Base_New_',p.ROOT.name+'_')
    text=text.replace('"DE_p15": "De_p15",','"DR_p15": "Dr_p15", "DE_p15": "De_p15",')
    text=text.replace(', "DE_m15": "De_m15"','')
    text=text.replace('    "DE_m15": ("delta_e_deg", "delta_e_negative", ("CX", "CZ", "Cm")),\n','')
    text=text.replace('"DE_p15", "DA_p10")','"DE_p15", "DA_p10", "DR_p15")')
    text=text.replace('DERIVATIVES = {','DERIVATIVES = {\n    "DR_p15": ("delta_r_deg", "dr", COMPONENTS),')
    text=text.replace('"r_aileron" "r_m_wing" "r_tail" "r_wing")','"r_aileron" "r_m_wing" "r_tail" "r_wing" "l_rudder" "r_rudder")')
    text=text.replace('default=2000','default=3000').replace('default=1000','default=800').replace('default=2e-5','default=1e-4')
    text=text.replace('default="on",\n                        help=', 'default="off",\n                        help=')
    text=text.replace('on 显示 Fluent 界面（默认），off 无界面运行','on 显示 Fluent 界面，off 无界面运行（默认）')
    text=text.replace('complete_five_state','complete_six_state').replace('五状态','六状态')
    text=text.replace('"left_aileron_deg", "right_aileron_deg", "flow_type",','"left_aileron_deg", "right_aileron_deg", "delta_r_deg", "bare_mass_kg", "nonstructural_mass_kg", "total_mass_kg", "flow_type",')
    text=text.replace('(ROOT / path).resolve().is_relative_to(ROOT)','within((ROOT / path).resolve(), ROOT)')
    text=text.replace('archive.resolve().is_relative_to(ROOT)','within(archive.resolve(), ROOT)')
    text=text.replace('shlex.join(command)',"' '.join(shlex.quote(x) for x in command)")
    text=text.replace('stop_request.unlink(missing_ok=True)','unlink_if_exists(stop_request)')
    text=text.replace('(work / LOCAL_MESH).unlink(missing_ok=True)','unlink_if_exists(work / LOCAL_MESH)')
    text=text.replace('(work / name).unlink(missing_ok=True)','unlink_if_exists(work / name)')
    # 所有worker共享清单读锁；汇总原子写在单独的排他锁下进行。
    text=text.replace('def export_results(cases, selected_ids, elapsed):','def _export_results(cases, selected_ids, elapsed):')
    text=text.replace('if old["status"] in SAVED and old.get("settings") == settings and not args.rerun:',
                      'if old["status"] in SAVED and settings_compatible(old, settings) and not args.rerun:')
    text=text.replace('if out["case"] != case or out["exit_code"] != 0:',
                      'if not same_case(out["case"], case) or out["exit_code"] != 0:')
    text=text.replace('if status.get("case") != case or status.get("exit_code") != 0:',
                      'if not same_case(status.get("case"), case) or status.get("exit_code") != 0:')
    text=text.replace('and old.get("case") == case',
                      'and same_case(old.get("case"), case)')
    text=text.replace('can_rerun = args.rerun and read_json(work / RESULT).get("case") == case',
                      'can_rerun = args.rerun and same_case(read_json(work / RESULT).get("case"), case)')
    text=text.replace('        result["complete_six_states"] = (\n'
                      '            all(result[s + "_status"] in SAVED for s in REQUIRED_STATES)\n'
                      '            and len({group[s]["solver_profile"] for s in REQUIRED_STATES if s in group}) == 1\n'
                      '        )\n'
                      '        if reference["status"] in SAVED:\n'
                      '            for component in ("CX", "CZ", "Cm"):\n'
                      '                result[component + "0"] = reference[component]\n'
                      '            for state, (angle, kind, comps) in DERIVATIVES.items():\n'
                      '                moved = group.get(state, {})\n'
                      '                if (moved.get("status") not in SAVED or\n'
                      '                        moved["solver_profile"] != reference["solver_profile"]):\n'
                      '                    continue',
                      '        profiles = {base_profile(group[s]["solver_profile"]) for s in REQUIRED_STATES if s in group}\n'
                      '        no_fmg = [s for s in REQUIRED_STATES if group.get(s, {}).get("solver_profile", "").endswith("_no_fmg")]\n'
                      '        result["solver_profile"] = base_profile(result.get("solver_profile", ""))\n'
                      '        result["complete_six_states"] = (\n'
                      '            all(result[s + "_status"] in SAVED for s in REQUIRED_STATES) and len(profiles) == 1\n'
                      '        )\n'
                      '        result["strict_same_fmg_init"] = result["complete_six_states"] and not no_fmg\n'
                      '        result["no_fmg_states"] = ";".join(no_fmg)\n'
                      '        if reference["status"] in SAVED:\n'
                      '            for component in ("CX", "CZ", "Cm"):\n'
                      '                result[component + "0"] = reference[component]\n'
                      '            for state, (angle, kind, comps) in DERIVATIVES.items():\n'
                      '                moved = group.get(state, {})\n'
                      '                if (moved.get("status") not in SAVED or\n'
                      '                        base_profile(moved["solver_profile"]) != base_profile(reference["solver_profile"])):\n'
                      '                    continue')
    text=text.replace('"solver_profile", "complete_six_states", *(s + "_status" for s in STATES),',
                      '"solver_profile", "complete_six_states", "strict_same_fmg_init", "no_fmg_states", *(s + "_status" for s in STATES),')
    helper='''
def base_profile(profile):
    return profile[:-7] if isinstance(profile, str) and profile.endswith("_no_fmg") else (profile or "")

def same_case(saved, current):
    # 动态重分配会重排节点内清单index，回读与重试校验仅忽略顺序编号index，所有物理与几何字段保持严格一致。
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    return ({k: v for k, v in saved.items() if k != "index"} ==
            {k: v for k, v in current.items() if k != "index"})

def settings_compatible(old, settings):
    saved = old.get("settings")
    if not isinstance(saved, dict):
        return False
    if saved == settings:
        return True
    if ({k: v for k, v in saved.items() if k != "min_iterations"} !=
            {k: v for k, v in settings.items() if k != "min_iterations"}):
        return False
    old_min = saved.get("min_iterations")
    new_min = settings.get("min_iterations")
    iteration = old.get("iteration")
    return (isinstance(old_min, int) and not isinstance(old_min, bool)
            and isinstance(new_min, int) and not isinstance(new_min, bool)
            and isinstance(iteration, int) and not isinstance(iteration, bool)
            and old_min >= new_min and iteration >= new_min)

def within(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False

def unlink_if_exists(path):
    try:
        path.unlink()
    except FileNotFoundError:
        pass

def export_results(cases, selected_ids, elapsed):
    import fcntl
    (ROOT / "results_analysis").mkdir(exist_ok=True)
    with (ROOT / "results_analysis" / ".export.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _export_results(cases, selected_ids, elapsed)

'''
    text=text.replace('def main(argv=None):',helper+'\ndef main(argv=None):')
    check='''        groups = defaultdict(set)
        for case in cases:
            groups[case["geometry_id"],case["mach"]].add(case["state"])
        if any(states != set(REQUIRED_STATES) for states in groups.values()):
            raise ValueError("每构型/Ma必须完整包含六状态")
'''
    text=text.replace('        all_count = len(cases)',check+'        all_count = len(cases)')
    text=text.replace('if not mesh_path(case).is_file():','if not mesh_path(case).is_file() or mesh_path(case).stat().st_size == 0:')
    ast.parse(text,feature_version=(3,8))
    return text


def mesher_module():
    # 复用相同的CAS面匹配与远场检查，仅扩展壁面数量。
    source=Path(mesher.__file__).read_text(encoding='utf-8')
    source=source.replace('"r_aileron", "r_m_wing", "r_tail", "r_wing",','"r_aileron", "r_m_wing", "r_tail", "r_wing", "l_rudder", "r_rudder",')
    source=source.replace('len(zones) != 12 + int(external)','len(zones) != 14 + int(external)')
    source=source.replace('!= 10 ||','!= 12 ||').replace('Expected 10 imported','Expected 12 imported')
    source=source.replace('if not np.array_equal(facets, after[name]):','if not same_facets(facets, after[name]):')
    module=type(mesher)('rt_mesher')
    module.__file__=mesher.__file__
    exec(compile(source,mesher.__file__,'exec'),module.__dict__)
    module.same_facets=same_facets
    return module


def same_facets(before,after,tolerance_mm=1e-4):
    """按面心和三顶点匹配，容纳ASCII精度引起的排序变化；不容纳重划面。"""
    if before.shape!=after.shape:return False
    a=before.reshape(-1,3,3);b=after.reshape(-1,3,3)
    distance,index=cKDTree(b.mean(axis=1)).query(a.mean(axis=1))
    if distance.max()>tolerance_mm or len(set(index))!=len(a):return False
    b=b[index]
    errors=[np.linalg.norm(a-b[:,list(order)],axis=2).max(axis=1)
            for order in p.itertools.permutations(range(3))]
    return bool(np.min(errors,axis=0).max()<=tolerance_mm)


def prepare(run=False):
    cases,geometries=build_plan(p.load_points())
    root=p.FLUENT
    (root/'results_analysis').mkdir(parents=True,exist_ok=True)
    p.ensure(root/'cases_manifest.json',p.base.json_bytes(dict(mesh_unit='mm',coefficient_frame='FRD',cases=cases)))
    p.save(root/'node_split_manifest.json',split_manifest(cases))
    p.ensure(root/'run_fluent_batch.py',portable_runner().encode('utf-8'))
    p.ensure(root/'fluent_case.jou.in',(p.HERE/'ma37b_fluent_multimach.jou.in').read_bytes())
    for name in ('watch_and_launch_fluent.py','run_ma37b_rt_node_worker.py'):
        p.ensure(root/name,(p.HERE/name).read_bytes())
    p.write_csv(root/'results_analysis/fluent_conditions.csv',cases)
    p.save(root/'geometry_manifest.json',geometries)
    if not run:
        return
    prepare_meshes(geometries)
    spec=importlib.util.spec_from_file_location('rt_runner',root/'run_fluent_batch.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    template=(root/'fluent_case.jou.in').read_text(encoding='utf-8')
    settings=dict(iterations=3000,min_iterations=800,window=200,tol=1e-4,check_every=50,tui_version='24.1')
    for c in cases:
        work=runner.mesh_path(c).parent/'prepared_journals'
        work.mkdir(exist_ok=True)
        journal=runner.make_journal(c,settings,template,gui='off')
        journal=journal.replace('/file/read-case "input_mesh.cas"','/file/read-case "../'+runner.mesh_path(c).name+'"')
        p.ensure(work/(runner.flight_tag(c)+'_'+c['state']+'.jou'),journal.encode('utf-8'))
    subprocess.run([sys.executable,'-B','-X','utf8',str(root/'run_fluent_batch.py'),'--all-mach','--check'],check=True)
    p.save(root/'results_analysis/analysis_summary.json',dict(status='LOCAL_INPUTS_CHECKED',cases=480,meshes=64,
           pointwise_passed=64,prepared_journals=480,fluent_solver='NOT_RUN'))


def prepare_meshes(geometries):
    root=p.FLUENT
    (root/'results_analysis').mkdir(parents=True,exist_ok=True)
    m=mesher_module()
    report=[]
    glyph=root/'external_mesh.glf'
    p.ensure(glyph,m.GLYPH.encode('ascii'))
    with tempfile.TemporaryDirectory(prefix='rt-pointwise-',dir=root/'results_analysis') as temp:
        for i,g in enumerate(geometries,1):
            target=root/g['mesh'];source=Path(g['source_cas'])
            log=root/'results_analysis'/('%d_%s.pointwise.log'%(g['geometry_id'],g['variant']))
            print('[Pointwise %d/64] %d %s'%(i,g['geometry_id'],g['variant']),flush=True)
            if not target.exists():
                staging=Path(temp)/'external.cas'
                with log.open('wb') as stream:
                    subprocess.run([str(m.TCLSH),str(glyph),str(source),str(staging)],cwd=temp,
                                   env=m.pointwise_env(),stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=600)
                stats=m.validate_mesh(source,staging,log)
                target.parent.mkdir(parents=True,exist_ok=True)
                staging.rename(target)
            else:
                stats=m.validate_mesh(source,target,log)
            report.append(dict(**g,**stats,status='PASS',wall_zones=list(p.WALLS)))
            p.save(root/'results_analysis/mesh_summary.json',dict(meshes=report,completed=len(report),failed=0))
    return report
