"""12区方向舵固定构型气动流水线；仅--run启动本地Sculptor/CBAERO/Pointwise。"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
import csv
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT))
import numpy as np
from scipy.spatial import cKDTree
import ma37b_base_workflow as base
import batch_max37b_cbaero as native
import ma37b_lowar_fastpanel_beta as fp
import build_max37b_aero_coefficients as model
from extract_cbaero_coefficients import COEFFICIENTS, GRAVITY_M_S2, calculate_alpha_trim, extract_project
from ma37b_body_structure import prepare_body_mass
from project_io.cbaero_fem_reader import read_native_msh
from prepare_max37b_cbaero import plan_projects, write_project
from Nastran.wide_mach_atmosphere import atmosphere

DATA = base.DATA_DIR
ROOT = DATA/'MA37B_RT_DOE_Base_61'
DELTA = DATA/'MA37B_RT_DOE_Base_61_Delta'
FAST = DATA/'MA37B_RT_Base_FastPanel_Beta_Ma0p6'
FLUENT = DATA/'MA37B_RT_Base_Fluent_5Mach_6states'
SOURCE = DATA/'sculptor/MA37B_Base_New_RudderTwist'
CONFIG = PROJECT/'project_config_rudder_twist_7775.json'
FLIGHTS = ((.6,5.,1.),(1.4,13.,1.),(4.,29.,1.),(8.,44.,.89),(12.,52.,.75))
FIT = (0,26,40,19,23,27,41,52,55,56,58,60)
VALIDATION = (32,44,22,36)
VARIANTS = (('De_m15',-15.,0.,0.),('De_p15',15.,0.,0.),
            ('Da_p10',0.,10.,0.),('Dr_p15',0.,0.,15.))
WALLS = ('elev','fuslage','l_aileron','l_m_wing','l_tail','l_wing',
         'r_aileron','r_m_wing','r_tail','r_wing','l_rudder','r_rudder')
NONSTRUCTURAL = 4000.


def save(path, value):
    native.atomic_write(Path(path), base.json_bytes(value))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('不写入空结果表')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ensure(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('已有输入与本轮不一致：'+str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def make_structure_config():
    value = json.loads((PROJECT/'project_config_rudder_twist_baseline.json').read_text(encoding='utf-8'))
    for region in (7,8,9,11,12,13):
        value['component_thickness_map']['region_'+str(region)] = .007
    value.update(wing_box_spar_web_thickness=.005, wing_box_rib_thickness=.005)
    return value


def config():
    return dict(root=str(ROOT), source=str(SOURCE), samples=60, seed=42,
                sampled_columns=list(base.BODY_COLUMNS), columns=list(base.BODY_COLUMNS),
                bounds=base.BODY_BOUNDS, structure_config=str(CONFIG),
                structure_method='sculptor_cubic_body_map', fixed_body={}, mode='base',
                setup=str(ROOT/'CBAERO_template/reference.stp'))


def shapes(delta=False):
    cfg = config()
    names = re.findall(r'(?m)^\t([A-Za-z_]\w*)\s*$',base.read_text(base.only_file(SOURCE,'.vol')))
    required={*base.BODY_COLUMNS,'Elev_deg','L_aileron_deg','R_aileron_deg','L_rudder_deg','R_rudder_deg'}
    if len(names)!=len(set(names)) or not required<=set(names):
        raise ValueError('12区Sculptor组缺失或重复')
    result = []
    for row in base.make_samples(cfg):
        sid = row['序号']
        for variant,de,da,dr in (VARIANTS if delta else (('Zero',0.,0.,0.),)):
            name = ROOT.name+'_'+str(sid)
            folder = (DELTA/name/variant) if delta else ROOT/name
            if delta:
                name += '_'+variant
            values = base.group_values(cfg,row,names,de,da)
            values.update(L_rudder_deg=dr, R_rudder_deg=dr)
            if set(values) != set(names):
                raise ValueError('12区控制组未完整覆盖')
            result.append(dict(id=sid, name=name, folder=folder, variant=variant,
                parameters=tuple(row[c] for c in base.BODY_COLUMNS), values=values,
                msh=folder/(name+'.msh'), cas=folder/(name+'.cas'), delta_e=de,delta_a=da,delta_r=dr))
    return result


def adapt_triangle_arrays(text, old_count, new_count):
    # 参考模板的6个逐面元常量数组；保留各数组之后的控制标量。
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    out, replaced = [], 0
    for value, group in itertools.groupby(lines):
        run = list(group)
        if len(run) >= old_count:
            if len(run) > old_count+4:
                raise ValueError('STP数组边界不明确')
            run = [value]*(len(run)-old_count+new_count)
            replaced += 1
        out.extend(run)
    if replaced != 6:
        raise ValueError('预期6个逐面元数组，实际'+str(replaced))
    result = '\n'.join(out)+'\n'
    native.validate_setup(result,new_count)
    return result


def prepare_template():
    template = native.load_template(base.DEFAULT_SETUP)
    target = ROOT/'CBAERO_template/reference.stp'
    mesh = SOURCE/(SOURCE.name+'.msh')
    n,m,_ = native.mesh_signature(mesh)
    if (n,m) != (7407,14810):
        raise ValueError('12区源网格节点/面数不符')
    ensure(target.with_suffix('.msh'),mesh.read_bytes())
    text = adapt_triangle_arrays(template['data']['.stp'].decode('ascii'),template['signature'][1],m)
    ensure(target,text.encode('ascii'))
    tags = {}
    for name,data in template['tags'].items():
        if name.endswith('.tag'):
            if len(data.split()) != template['signature'][1]+1:
                raise ValueError('模板不是全表面标签')
            data = ('\n'.join(map(str,[m,*range(1,m+1)]))+'\n').encode('ascii')
        else:
            data = re.sub(rb'^\d+',str(m).encode(),data)
        tags[name.replace(template['source'].stem,'reference')] = data.replace(template['source'].stem.encode(),b'reference')
    for name,data in tags.items():
        ensure(target.parent/'TaggedRegions'/name,data)
    for suffix,data in template['data'].items():
        if suffix != '.stp':
            ensure(target.with_suffix(suffix),data.replace(template['source'].stem.encode(),b'reference'))
    return native.load_template(target)


def mass_state(shape):
    name = ROOT.name+'_'+str(shape['id'])
    state = json.loads((ROOT/name/'structure/results_analysis/mass_properties.json').read_text(encoding='utf-8'))
    if state['status'] != 'PASS' or state['shape_id'] != shape['id']:
        raise ValueError('结构质量未验收')
    return dict(bare_mass_kg=state['mass_kg'], nonstructural_mass_kg=NONSTRUCTURAL,
                total_mass_kg=state['mass_kg']+NONSTRUCTURAL, cg_basic_m=state['cg_m'],
                inertia_cg_kg_m2=state['inertia_cg_components_kg_m2'])


def prepare_geometry(delta=False):
    root = DELTA if delta else ROOT
    root.mkdir(parents=True,exist_ok=True)
    prepare_template()
    cfg = dict(config(),root=str(root))
    base.prepare_geometry(cfg,shapes(delta),600)


def prepare_mass(workers):
    ensure(CONFIG,base.json_bytes(make_structure_config()))
    zero = shapes()
    prepare_body_mass(zero[0],config())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(prepare_body_mass,s,config()):s for s in zero[1:]}
        for i,future in enumerate(as_completed(futures),1):
            state = future.result()
            print('[结构 %d/60] %s %.6f kg' % (i,state['shape'],state['mass_kg']),flush=True)
    rows=[]
    for shape in zero:
        state=mass_state(shape)
        rows.append(dict(shape_id=shape['id'], **dict(zip(base.BODY_COLUMNS,shape['parameters'])),
            **{k:state[k] for k in ('bare_mass_kg','nonstructural_mass_kg','total_mass_kg')},
            **dict(zip(('cg_x_m','cg_y_m','cg_z_m'),state['cg_basic_m'])),
            **dict(zip(('Ixx_kg_m2','Iyy_kg_m2','Izz_kg_m2','Ixy_kg_m2','Ixz_kg_m2','Iyz_kg_m2'),state['inertia_cg_kg_m2']))))
    write_csv(ROOT/'results_analysis/structure_mass_properties.csv',rows)
    save(ROOT/'design_metadata.json',dict(sampling='reference + 60 LHS seed=42',
         ch33_tip_twist_domain_deg=[-15,15],ch33_screening='skip_9_points_direct_61_LHS',
         structural_thickness_mm=[7,7,7,5],nonstructural_mass_kg=NONSTRUCTURAL,
         sculptor_rudder_aliases={'Dr_L_deg':'L_rudder_deg','Dr_R_deg':'R_rudder_deg'}))


def flight_cases(shape, point=None):
    mass=mass_state(shape)
    if point is None:
        zero=shapes()[shape['id']]
        sref,cref,bref=base.geometry_reference(zero['msh'])
    else:
        sref,cref,bref=(point[k] for k in ('sref','cref','bref'))
    rows=[]
    for ma,h,nz in FLIGHTS:
        if point is not None and point['mach'] != ma:
            continue
        atm=atmosphere(h*1000.)
        q=.5*atm['density_kg_m3']*(ma*atm['speed_of_sound_m_s'])**2
        alphas=[point['alpha_ref_deg']] if point else ([0,5,10,15,20] if ma<4 else [0,5,10,15,20,30,40])
        for a,b in itertools.product(alphas,[0.] if point else [0.,2.,5.]):
            rows.append(dict(case_id=str(len(rows)),height_km=h,mach=ma,load_factor=nz,
                q_pa=q,q_bar=q/1e5,q_kpa=q/1000.,rho=atm['density_kg_m3'],sound_speed=atm['speed_of_sound_m_s'],
                sref=sref,cref=cref,bref=bref,cg_m=mass['cg_basic_m'],mass_kg=mass['total_mass_kg'],
                **mass,alpha_deg=a,beta_deg=b))
    return rows


def prepare_cbaero(delta=False,only_shape_ids=None):
    template=prepare_template()
    points=load_points() if delta else None
    metadata=[]
    for shape in shapes(delta):
        if only_shape_ids is not None and shape['id'] not in only_shape_ids:
            continue
        groups=[flight_cases(shape,p) for p in points if p['shape_id']==shape['id']] if delta else [flight_cases(shape)]
        for cases in groups:
            for ma,h,nz in FLIGHTS:
                selected=[c for c in cases if c['mach']==ma]
                if not selected:
                    continue
                old_h={.6:10.,1.4:15.,4.:30.,8.:40.,12.:50.}[ma]
                tag=base.project_tag(old_h,ma)
                control=base.DEFAULT_ROOT/(base.DEFAULT_ROOT.name+'_0')/'CBAERO'/tag/(base.DEFAULT_ROOT.name+'_0_'+tag+'.cbaero')
                for plan in plan_projects([shape],{shape['name']:selected},control):
                    write_project(plan)
                    native.prepare_text(plan,template)
                    metadata.append(dict(shape_id=shape['id'],variant=shape['variant'],
                        project=plan['input'].relative_to(DELTA if delta else ROOT).as_posix(),cases=selected))
    path=(DELTA if delta else ROOT)/'projects_manifest.json'
    if only_shape_ids is not None and path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        by_project={e['project']:e for e in previous}
        by_project.update({e['project']:e for e in metadata})
        metadata=list(by_project.values())
    save(path,metadata)
    return metadata


def solve_project(root, entry, timeout):
    root=Path(root)
    path=root/entry['project']
    refs,axes=native.read_control(path)
    project=dict(input=path,mesh=path.with_suffix('.msh'),references=refs,axes=axes)
    record_path=path.with_suffix('.completion.json')
    if record_path.exists():
        record=json.loads(record_path.read_text(encoding='utf-8'))
        native.verify_reusable_result(project,record)
        return record
    if path.with_suffix('.solver.log').exists():
        raise ValueError('已有未验收求解现场：'+str(path))
    exe=native.program('cbaero')
    elapsed=native.run_solver(project,exe,native.child_environment(exe),timeout=timeout,mode='auto')
    record=dict(project=entry['project'],state='OUTPUT_CHECKS_PASSED',native_exit_code=0,
        elapsed_seconds=elapsed,solver_log=path.with_suffix('.solver.log').relative_to(root).as_posix(),
        solver_mode=project.get('solver_mode_used','direct'),references=refs,
        case_count=math.prod(map(len,axes)),**dict(zip(('mach','q_bar','alpha_deg','beta_deg'),map(list,axes))))
    if 'native_compat' in project:
        record['native_compat']=project['native_compat']
    save(record_path,record)
    return record


def run_cbaero(root,workers,timeout):
    entries=json.loads((root/'projects_manifest.json').read_text(encoding='utf-8'))
    # 各原生项目位于独立目录；控制台捕获也由独立Python子进程隔离。
    records=[]
    pilot=[e for e in entries if e['shape_id']==0]
    rest=[e for e in entries if e['shape_id']!=0]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in (pilot,rest):
            futures={pool.submit(solve_project,str(root),e,timeout):e for e in group}
            for future in as_completed(futures):
                entry=futures[future]
                try:
                    records.append(future.result())
                    if root==FAST:
                        path=root/entry['project'];refs,axes=native.read_control(path)
                        values=fp.native_values(dict(input=path,mesh=path.with_suffix('.msh'),references=refs,axes=axes))
                        if any(not math.isfinite(v[c]) or abs(v[c])>10 for v in values for c in COEFFICIENTS):
                            raise ValueError('FastPanel系数量级异常')
                        current=records[-1]
                        current['longitudinal_drag_nonpositive']=any(v['CD']<=0 for v in values)
                        current['use']='CY_Cl_Cn_beta_increment_only'
                except Exception as error:
                    save(root/'results_analysis/analysis_summary.json',dict(stage=native.STAGE,
                         state='FAILED',error=str(error),failed_project=entry['project'],projects=records))
                    raise
                save(root/'results_analysis/analysis_summary.json',dict(stage=native.STAGE,
                    state='RUNNING' if len(records)<len(entries) else 'OUTPUT_CHECKS_PASSED',projects=records,
                    workers=workers,shape_0_pilot='PASSED' if len(records)>=len(pilot) else 'RUNNING'))
                print('[CBAERO %d/%d] %s' % (len(records),len(entries),entry['project']),flush=True)
    return records


def run_zero_as_mass_ready(workers=8,timeout=3600.):
    """独立质量积分进行时，按已通过的构型供给Zero队列；不读取未完成BDF。"""
    registered=set();pending={};records=[];started=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(registered)<61 or pending:
            ready=[]
            for s in shapes():
                path=s['folder']/'structure/results_analysis/mass_properties.json'
                if s['id'] not in registered and path.is_file():
                    mass_state(s)
                    ready.append(s['id'])
            if ready:
                entries=prepare_cbaero(only_shape_ids=ready)
                for e in entries:
                    if e['shape_id'] in ready:
                        pending[pool.submit(solve_project,str(ROOT),e,timeout)]=e
                registered.update(ready)
            if pending:
                done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    entry=pending.pop(future)
                    records.append(future.result())
                    save(ROOT/'results_analysis/analysis_summary.json',dict(stage=native.STAGE,
                         state='RUNNING',projects=records,workers=workers,shape_0_pilot='PASSED'))
                    print('[Zero %d/305] %s'%(len(records),entry['project']),flush=True)
            else:
                time.sleep(5)
            if time.monotonic()-started>7200:
                raise TimeoutError('等待61构型质量/Zero队列超过2小时')
    if len(records)!=305:raise ValueError('Zero未完整覆盖305项目')
    save(ROOT/'results_analysis/analysis_summary.json',dict(stage=native.STAGE,
         state='OUTPUT_CHECKS_PASSED',projects=records,workers=workers,shape_0_pilot='PASSED'))


def read_rows(root, entry, shape):
    path=root/entry['project']
    record=json.loads(path.with_suffix('.completion.json').read_text(encoding='utf-8'))
    values=extract_project(path,shape,entry['cases'],record)
    rows=[dict(c, **dict(zip(COEFFICIENTS,values[int(c['case_id'])])) ,
               **{'Alpha (deg)':c['alpha_deg'],'Beta (deg)':c['beta_deg']}) for c in entry['cases']]
    for row in rows:
        expected=model.wind_to_frd([row[c] for c in ('CL','CD','CS')],math.radians(row['alpha_deg']),math.radians(row['beta_deg']))
        if any(not math.isclose(a,b,rel_tol=2e-6,abs_tol=1e-6) for a,b in zip(model.native_frd(row)[:3],expected)):
            raise ValueError('原生风轴与FRD力不一致：'+str(path))
    return rows


def extract_zero(only_shape_ids=None):
    entries=json.loads((ROOT/'projects_manifest.json').read_text(encoding='utf-8'))
    zeros=shapes()
    points=[]
    for entry in entries:
        if only_shape_ids is not None and entry['shape_id'] not in only_shape_ids:
            continue
        rows=read_rows(ROOT,entry,zeros[entry['shape_id']])
        values={int(r['case_id']):tuple(r[c] for c in COEFFICIENTS) for r in rows}
        alpha,note=calculate_alpha_trim(rows,values,rows[0]['total_mass_kg'],rows[0]['load_factor'])
        if alpha is None:
            raise ValueError(str(entry['shape_id'])+'/'+str(rows[0]['mach'])+': '+note)
        first=rows[0]
        points.append(dict(shape_id=entry['shape_id'],alpha_ref_deg=alpha,
            **{k:first[k] for k in ('mach','height_km','load_factor','sref','cref','bref','q_pa','q_bar',
                                   'bare_mass_kg','nonstructural_mass_kg','total_mass_kg','cg_basic_m')}))
    path=ROOT/'results_analysis/reference_points.json'
    if only_shape_ids is not None and path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        by_point={(v['shape_id'],v['mach']):v for v in previous}
        by_point.update({(v['shape_id'],v['mach']):v for v in points})
        points=list(by_point.values())
    save(path,points)
    write_csv(ROOT/'results_analysis/reference_points.csv',points)
    return points


def run_delta_as_zero_ready(workers=4,timeout=3600.):
    """五Ma Zero齐备后才提取该构型参考攻角并供给Delta队列。"""
    registered=set();pending={};records=[];started=time.monotonic();pilot_passed=False
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(registered)<61 or pending:
            zero_entries=json.loads((ROOT/'projects_manifest.json').read_text(encoding='utf-8'))
            ready=[]
            for sid in range(61):
                group=[e for e in zero_entries if e['shape_id']==sid]
                if sid not in registered and len(group)==5 and all(
                        (ROOT/e['project']).with_suffix('.completion.json').is_file() for e in group):
                    if pilot_passed or sid==0:ready.append(sid)
            if ready:
                extract_zero(only_shape_ids=ready)
                entries=prepare_cbaero(True,only_shape_ids=ready)
                for e in entries:
                    if e['shape_id'] in ready:
                        pending[pool.submit(solve_project,str(DELTA),e,timeout)]=e
                registered.update(ready)
            if pending:
                done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    entry=pending.pop(future);records.append(future.result())
                    print('[Delta %d/1220] %s'%(len(records),entry['project']),flush=True)
                if 0 in registered and not any(e['shape_id']==0 for e in pending.values()):pilot_passed=True
                save(DELTA/'results_analysis/analysis_summary.json',dict(stage=native.STAGE,
                     state='RUNNING',projects=records,workers=workers,shape_0_pilot='PASSED' if pilot_passed else 'RUNNING'))
            else:time.sleep(5)
            if time.monotonic()-started>7200:raise TimeoutError('等待61构型参考攻角/Delta超过2小时')
    if len(records)!=1220:raise ValueError('Delta未完整覆盖1220项目')
    save(DELTA/'results_analysis/analysis_summary.json',dict(stage=native.STAGE,
         state='OUTPUT_CHECKS_PASSED',projects=records,workers=workers,shape_0_pilot='PASSED'))


def load_points():
    return json.loads((ROOT/'results_analysis/reference_points.json').read_text(encoding='utf-8'))


def write_conditions_tables():
    points={(v['shape_id'],v['mach']):v for v in load_points()}
    for root,delta in ((ROOT,False),(DELTA,True)):
        lookup={(s['id'],s['variant']):s for s in shapes(delta)}
        entries=json.loads((root/'projects_manifest.json').read_text(encoding='utf-8'))
        rows=[]
        for e in entries:
            shape=lookup[e['shape_id'],e['variant']]
            for c in e['cases']:
                point=points[e['shape_id'],c['mach']]
                rows.append(dict(row_id=len(rows)+1,shape_id=e['shape_id'],variant=e['variant'],
                    project=e['project'],**dict(zip(base.BODY_COLUMNS,shape['parameters'])),
                    **{k:c[k] for k in ('height_km','mach','alpha_deg','beta_deg','load_factor','q_pa','sref','cref','bref',
                                         'bare_mass_kg','nonstructural_mass_kg','total_mass_kg')},
                    alpha_ref_deg=point['alpha_ref_deg'],delta_e_deg=shape['delta_e'],delta_a_deg=shape['delta_a'],
                    delta_r_deg=shape['delta_r'],Dr_L_deg=shape['delta_r'],Dr_R_deg=shape['delta_r'],
                    **dict(zip(('cg_x_m','cg_y_m','cg_z_m'),c['cg_basic_m']))))
        write_csv(root/'results_analysis/cbaero_conditions.csv',rows)


def remap_wake(text, surface, tolerance=.125):
    lines=text.splitlines()
    start=next(i for i,l in enumerate(lines) if l.strip()=='Wake Nodes:')+1
    count=int(lines[start])
    wake=np.array([l.split() for l in lines[start+1:start+1+count]],float)
    end=next(i for i,l in enumerate(lines) if l.strip()=='Wake Tris:')+1
    triangles=[l.split() for l in lines[end+1:end+1+int(lines[end])]]
    groups={}
    for i,p in enumerate(wake):
        groups.setdefault(tuple(p[1:]),[]).append(i)
    group_list=list(groups.values())
    owners={i:g for g,ids in enumerate(group_list) for i in ids}
    parent=list(range(len(group_list)))
    def find(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    for tri in triangles:
        group_ids=[owners[int(x)-1] for x in tri[:3]]
        for g in group_ids[1:]:parent[find(g)]=find(group_ids[0])
    keep,anchors,log=[],[],[]
    for indices in groups.values():
        anchor=min(indices,key=lambda i:wake[i,0])
        distance,node=cKDTree(surface).query(wake[anchor],k=2)
        valid=distance[0]<=tolerance and distance[1]-distance[0]>1e-8
        log.append(dict(original_anchor=wake[anchor].tolist(),distance_m=float(distance[0]),
                        retained=bool(valid),surface_node_index_0based=int(node[0])))
        anchors.append((indices,anchor,int(node[0])))
    invalid_components={find(g) for g,r in enumerate(log) if not r['retained']}
    for g,r in enumerate(log):
        r['retained']=find(g) not in invalid_components
        r['strip_component']=find(g)
    anchors=[a for g,a in enumerate(anchors) if log[g]['retained']]
    for indices,_,_ in anchors:keep.extend(indices)
    if not anchors:
        raise ValueError('全部FastPanel尾迹锚点不匹配')
    keep=sorted(keep)
    numbering={old+1:new+1 for new,old in enumerate(keep)}
    tris=[]
    for tri in triangles:
        if all(int(x) in numbering for x in tri[:3]):
            tri[:3]=[str(numbering[int(x)]) for x in tri[:3]]
            tri[3]=str(len(tris)+1)
            tris.append(' '.join(tri))
    for indices,anchor,node in anchors:
        wake[indices]=surface[node]+wake[indices]-wake[anchor]
    lines[end:end+1+len(triangles)]=[str(len(tris)),*tris]
    lines[start:start+1+count]=[str(len(keep)),*[' '.join('%.12e'%x for x in wake[i]) for i in keep]]
    result='\n'.join(lines)+'\n'
    # 后续按12区节点索引映射，每个保留锚点直接贴合本轮表面。
    return result,log


def native_edges(mesh):
    edges={}
    for tri in mesh.connectivity-1:
        for i,j in ((0,1),(1,2),(2,0)):
            edges.setdefault(tuple(sorted((int(tri[i]),int(tri[j])))),len(edges)+1)
    return edges


def remap_kutta_edges(text,anchors,old_mesh,new_mesh):
    """同步STP原生Kutta边编号及尾迹三角形的条带身份。"""
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    i=lines.index('Wake Edges:')+1
    count=int(lines[i]);rows=[line.split() for line in lines[i+2:i+2+count]]
    old={index:pair for pair,index in native_edges(old_mesh).items()}
    new=native_edges(new_mesh);pairs=np.asarray(list(new));xyz=new_mesh.xyz[pairs]
    original=np.asarray([r['original_anchor'] for r in anchors])
    mapping={};output=[];log=[]
    for old_index,row in enumerate(rows,1):
        pts=old_mesh.xyz[list(old[int(row[0])])]
        distance,match=cKDTree(original).query(pts)
        if distance.max()>2e-6 or len(set(match))!=2:
            raise ValueError('旧Kutta边编号未复现参考尾迹两锚点')
        retained=all(anchors[int(j)]['retained'] for j in match)
        record=dict(old_strip=old_index,old_edge_id=int(row[0]),retained=retained)
        if retained:
            forward=np.linalg.norm(xyz-pts,axis=2).max(axis=1)
            reverse=np.linalg.norm(xyz[:,::-1]-pts,axis=2).max(axis=1)
            score=np.minimum(forward,reverse);best=int(score.argmin())
            row[0]=str(new[tuple(pairs[best])])
            output.append(' '.join(row));mapping[old_index]=len(output)
            record.update(new_edge_id=int(row[0]),edge_endpoint_max_movement_m=float(score[best]))
        log.append(record)
    j=lines.index('Wake Tris:')+1
    for index in range(j+1,j+1+int(lines[j])):
        row=lines[index].split()
        for field in (4,5):
            if int(row[field]) not in mapping:
                raise ValueError('剔除条带仍被尾迹三角形引用')
            row[field]=str(mapping[int(row[field])])
        lines[index]=' '.join(row)
    lines[i:i+2+count]=[str(len(output)),lines[i+1],*output]
    return '\n'.join(lines)+'\n',log


def prepare_fastpanel(only_shape_ids=None):
    reference=DATA/'MA37B_DOE_Base_New/FastPanel_reference/reference.stp'
    raw=reference.read_text(encoding='ascii')
    old_count=native.mesh_signature(reference.with_suffix('.msh'))[1]
    zero=shapes()
    surface=fp.mesh_points(zero[0]['msh'])
    text=adapt_triangle_arrays(raw,old_count,14810)
    text,logs=remap_wake(text,surface)
    text,edge_logs=remap_kutta_edges(text,logs,read_native_msh(reference.with_suffix('.msh')),
                                   read_native_msh(zero[0]['msh']))
    save(FAST/'results_analysis/wake_remapping.json',dict(source=str(reference),
        remap_tolerance_m=.125,post_snap_anchor_tolerance_m=2e-6,surface_nodes=7407,
        anchors=logs,kutta_edges=edge_logs,dropped_anchors=sum(not r['retained'] for r in logs),
        dropped_strips=sum(not r['retained'] for r in edge_logs)))
    template=prepare_template()
    zero_entries=json.loads((ROOT/'projects_manifest.json').read_text(encoding='utf-8'))
    source_lookup={(e['shape_id'],e['cases'][0]['mach']):ROOT/e['project'] for e in zero_entries}
    point_lookup={(v['shape_id'],v['mach']):v for v in load_points()}
    entries=[]
    for shape in zero:
        if only_shape_ids is not None and shape['id'] not in only_shape_ids:
            continue
        p=point_lookup[shape['id'],.6]
        case=flight_cases(shape,p)[0]
        source=source_lookup[shape['id'],.6]
        path=FAST/shape['name']/(shape['name']+'_FastPanel.cbaero')
        control=fp.replace_axis(source.read_text(encoding='ascii'),'Angle of Attack',[p['alpha_ref_deg']])
        control=fp.replace_axis(control,'Angle of SideSlip',[0.,5.])
        ensure(path,control.encode('ascii'))
        ensure(path.with_suffix('.msh'),shape['msh'].read_bytes())
        setup,movement=fp.mapped_wakes(text,surface,fp.mesh_points(shape['msh']))
        own=dict(template,data=dict(template['data'],**{'.stp':setup.encode('ascii')}))
        native.prepare_text(dict(input=path),own)
        entries.append(dict(shape_id=shape['id'],project=path.relative_to(FAST).as_posix(),
                            alpha_deg=p['alpha_ref_deg'],wake_movement_m=movement))
    save(FAST/'projects_manifest.json',entries)
    return entries


def finish_coefficients():
    zeros=shapes();deltas={(s['id'],s['variant']):s for s in shapes(True)}
    ze=json.loads((ROOT/'projects_manifest.json').read_text(encoding='utf-8'))
    de=json.loads((DELTA/'projects_manifest.json').read_text(encoding='utf-8'))
    fe=json.loads((FAST/'projects_manifest.json').read_text(encoding='utf-8'))
    points={(v['shape_id'],v['mach']):v for v in load_points()}
    controls={(e['shape_id'],e['variant'],e['cases'][0]['mach']):read_rows(DELTA,e,deltas[e['shape_id'],e['variant']])[0] for e in de}
    fps={}
    fp_diagnostics=[]
    for e in fe:
        path=FAST/e['project'];refs,axes=native.read_control(path)
        project=dict(input=path,mesh=path.with_suffix('.msh'),references=refs,axes=axes)
        record=json.loads(path.with_suffix('.completion.json').read_text(encoding='utf-8'))
        native.verify_reusable_result(project,record)
        point=points[e['shape_id'],.6]
        expected=dict(Sref=point['sref'],Cref=point['cref'],Bref=point['bref'],
                      **dict(zip(('X_cg','Y_cg','Z_cg'),point['cg_basic_m'])))
        if any(not math.isclose(refs[k],v,rel_tol=1e-10,abs_tol=1e-10) for k,v in expected.items()):
            raise ValueError('FastPanel与Zero裸质心/参考量不同')
        if (axes[0]!=(.6,) or len(axes[1])!=1 or not math.isclose(axes[1][0],point['q_bar'],rel_tol=1e-10)
                or len(axes[2])!=1 or not math.isclose(axes[2][0],point['alpha_ref_deg'],abs_tol=1e-10) or axes[3]!=(0.,5.)):
            raise ValueError('FastPanel参考攻角/侧滑轴不同')
        fps[e['shape_id']]=fp.native_values(project)
        trefftz=' '.join(path.with_suffix('.'+c+'.dat').read_text(encoding='ascii') for c in ('CLtrefftz','CDtrefftz'))
        fp_diagnostics.append(dict(shape_id=e['shape_id'],
            longitudinal_drag_nonpositive=any(v['CD']<=0 for v in fps[e['shape_id']]),
            trefftz_nonfinite=bool(re.search(r'\b(?:nan|inf(?:inity)?)\b',trefftz,re.I))))
    result=[]
    for e in ze:
        sid=e['shape_id'];rows=read_rows(ROOT,e,zeros[sid]);ma=rows[0]['mach']
        p=points[sid,ma]
        a=p['alpha_ref_deg']
        c0,da,_=model.curve_at([r for r in rows if r['beta_deg']==0],a,0.)
        lift_residual=p['q_pa']*p['sref']*c0[0]-p['load_factor']*p['total_mass_kg']*GRAVITY_M_S2
        if abs(lift_residual)>1e-5:raise ValueError('参考攻角未复现总质量升力平衡')
        c2,_,_=model.curve_at([r for r in rows if r['beta_deg']==2],a,2.)
        db=[(x-y)/math.radians(2) for x,y in zip(c2,c0)]
        if ma==.6:
            db,_=fp.combined_beta(c0,*fps[sid],a)
        r=dict(p,**dict(zip(base.BODY_COLUMNS,zeros[sid]['parameters'])))
        r['lift_balance_residual_N']=lift_residual
        r.pop('cg_basic_m')
        r.update(dict(zip(('cg_x_m','cg_y_m','cg_z_m'),p['cg_basic_m'])))
        for c,v,d,b in zip(model.MODEL_COEFFICIENTS,c0,da,db):
            r[c+'0']=v;r[c+'_alpha']=d;r[c+'_beta']=b
        moved_controls={}
        for variant,_,_,_ in VARIANTS:
            moved=model.control_at(controls[sid,variant,ma])
            moved_controls[variant]=moved
            kind,step={'De_m15':('delta_e_negative',-15.),'De_p15':('delta_e',15.),
                       'Da_p10':('delta_a',10.),'Dr_p15':('dr',15.)}[variant]
            if variant=='De_p15':kind='delta_e_positive'
            for c,v,ref in zip(model.MODEL_COEFFICIENTS,moved,c0):
                r[c+'_'+kind]=(v-ref)/math.radians(step)
        h=math.radians(15.)
        for c,minus,plus,reference in zip(model.MODEL_COEFFICIENTS,moved_controls['De_m15'],moved_controls['De_p15'],c0):
            r[c+'_delta_e']=(plus-minus)/(2*h)
            r[c+'_delta_e_quadratic']=(plus+minus-2*reference)/(h*h)
        if any(isinstance(v,(int,float)) and not math.isfinite(v) for v in r.values()):
            raise ValueError('提取结果存在非有限值')
        result.append(r)
    if len(result)!=305:
        raise ValueError('应为305组模型系数')
    write_csv(ROOT/'results_analysis/rt_base_61_cbaero_model_coefficients.csv',result)
    save(ROOT/'results_analysis/model_coefficients.json',result)
    save(FAST/'results_analysis/coefficient_use_summary.json',dict(
        use='CY_Cl_Cn_beta_increment_only',surface_coefficient_and_pressure_checks='PASS',
        longitudinal_drag_nonpositive_projects=sum(r['longitudinal_drag_nonpositive'] for r in fp_diagnostics),
        trefftz_nonfinite_projects=sum(r['trefftz_nonfinite'] for r in fp_diagnostics),projects=fp_diagnostics))
    write_conditions_tables()
    return result


def descriptions(state=None):
    details={ROOT:'61个零舵偏机身构型、305个CBAERO项目与61份7775结构BDF。',
             DELTA:'61构型各De_m15、De_p15、Da_p10、Dr_p15，1220个CBAERO项目。',
             FAST:'61构型Ma0.6、参考攻角处beta=0/+5的FastPanel项目。',
             FLUENT:'16构型各4份12壁面10 mm T-Rex网格，5 Ma×6状态共480例。'}
    for root,purpose in details.items():
        analysis=root/'results_analysis';analysis.mkdir(parents=True,exist_ok=True)
        content=('最终采用任务：'+root.name+'；状态：'+(state or '本地计算进行中')+'\n'+purpose+
            '\n表面网格：7407节点/14810三角面；12壁面；结构校准厚度[7,7,7,5] mm。\n'+
            '数值口径：CBAERO 6.0.5沿用来源气动方法；参考攻角唯一有界，升力平衡残差小于等于1e-5 N；Pointwise 10 mm T-Rex、min_vol>0；Fluent输入为3000/1000步、200步窗口、tol=1e-4。\n'+
            '报告：results_analysis/；总体验收为MA37B_RT_DOE_Base_61/results_analysis/local_delivery_summary.json。\n来源：'+str(SOURCE)+
            '（只读几何）；project_config_rudder_twist_baseline.json→project_config_rudder_twist_7775.json（仅厚度校准）。\n'+
            '质量：裸结构自重按本构型几何积分；参考攻角使用裸结构+4000 kg，矩心为裸结构BASIC质心。\n'+
            '入口：DOE_Calcu_process/ma37b_rt_base_aero_pipeline.py；geometry→mass→zero→reference→delta/fastpanel→coefficients→fluent→check。\n'+
            '五组Ma/km/n_z：0.6/5/1、1.4/13/1、4/29/1、8/44/0.89、12/52/0.75。\n'+
            '输出：编号目录保存几何/原生输入输出；structure保存本构型唯一结构BDF；results_analysis保存汇总。\n'+
            '三节点远端上传/启动由独立验收后执行；本地仅检查Fluent输入。历史10区及原output本次未参与。\n'+
            '详细参数见docs/ma37b_rt_base_aero_pipeline.md；原生项目状态见results_analysis/analysis_summary.json。\n')
        (root/'任务说明.txt').write_text(content,encoding='utf-8')
        files={ROOT:'structure_mass_properties.csv：裸结构/非结构/总质量kg、BASIC质心m、质心惯量kg·m²。reference_points.json/csv：五Ma参考攻角deg、质量、参考量及矩心。rt_base_61_cbaero_model_coefficients.csv及model_coefficients.json：FRD静态系数与每rad导数，JSON供工作簿重建。cbaero_conditions.csv为5673行Zero计算工况。local_delivery_summary.json为本地总体验收。\n',
               DELTA:'analysis_summary.json：本轮舵偏原生求解状态；每个项目.completion.json记录当前工况/参考量/退出兼容性。cbaero_conditions.csv为1220行舵偏工况，含Dr两侧实际角度及质量/裸质心。\n',
               FAST:'wake_remapping.json：参考尾迹锚点到12区表面的匹配、槽区条带剔除和Kutta边重编号。analysis_summary.json：61项目状态。coefficient_use_summary.json登记侧滑采用范围及纵向/Trefftz实测状态；initial_pilot_diagnosis.json和initial_pilot.solver.log保存重编号修复前的必要先导记录。\n',
               FLUENT:'mesh_summary.json：64网格12壁面完整性、体积mm³与节点/单元数。fluent_conditions.csv：480例质量/工况与BASIC裸质心。analysis_summary.json：本地包校验。watchdog/worker JSON为节点运行时状态。\n'}
        (analysis/'文件说明.txt').write_text(files[root],encoding='utf-8')


def check_local():
    summary=dict(structures=0,zero_projects=0,delta_projects=0,fastpanel_projects=0,
                 meshes=0,prepared_journals=0,model_rows=0,missing=0,nan=0)
    if json.loads(CONFIG.read_text(encoding='utf-8'))!=make_structure_config():
        raise ValueError('7775配置存在非厚度差异')
    zero_shapes=shapes()
    masses={}
    source_signature=native.mesh_signature(SOURCE/(SOURCE.name+'.msh'))
    for s in zero_shapes:
        mass=mass_state(s)
        masses[s['id']]=mass
        if not (s['folder']/'structure/structure.bdf').is_file():raise FileNotFoundError(s['folder'])
        if any(not math.isfinite(v) for k in ('cg_basic_m','inertia_cg_kg_m2') for v in mass[k]):
            raise ValueError('质量特性非有限')
        if native.mesh_signature(s['msh']) != source_signature:
            raise ValueError('Zero表面拓扑改变')
        summary['structures']+=1
    for point in load_points():
        state=masses[point['shape_id']]
        if (point['bare_mass_kg']!=state['bare_mass_kg'] or point['total_mass_kg']!=state['total_mass_kg']
                or point['nonstructural_mass_kg']!=NONSTRUCTURAL or point['cg_basic_m']!=state['cg_basic_m']):
            raise ValueError('参考攻角总质量或裸质心来源不一致')
    for root,expected,key in ((ROOT,305,'zero_projects'),(DELTA,1220,'delta_projects'),(FAST,61,'fastpanel_projects')):
        entries=json.loads((root/'projects_manifest.json').read_text(encoding='utf-8'))
        if len(entries)!=expected:raise ValueError('项目数不符：'+root.name)
        for e in entries:
            path=root/e['project'];r=json.loads(path.with_suffix('.completion.json').read_text(encoding='utf-8'))
            if r['state']!='OUTPUT_CHECKS_PASSED' or r['native_exit_code']!=0:raise ValueError('原生项目未通过')
            if not path.with_suffix('.adb').is_file():raise FileNotFoundError(path.with_suffix('.adb'))
            summary[key]+=1
    with (ROOT/'results_analysis/rt_base_61_cbaero_model_coefficients.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=305:raise ValueError('模型汇总应为305行')
    for row in rows:
        for k,v in row.items():
            if v=='' or not math.isfinite(float(v)):raise ValueError('汇总存在缺失/非有限：'+k)
        for c in model.FRD:
            if c+'_dr' not in row:raise ValueError('缺方向舵导数')
    summary['model_rows']=len(rows)
    from openpyxl import load_workbook
    book=load_workbook(DATA/'MA37B_RT_Base_AeroCoefficients.xlsx',read_only=True,data_only=True)
    try:
        saved_rows=list(book['模型系数'].values)
        if len(saved_rows)!=306:raise ValueError('工作簿系数行数不符')
        headers=saved_rows[0]
        for key in ('bare_mass_kg','nonstructural_mass_kg','total_mass_kg','CY_dr','Cl_dr','Cn_dr'):
            if key not in headers:raise ValueError('工作簿缺少'+key)
        if list(headers)!=list(rows[0]):raise ValueError('工作簿与CSV列不一致')
        for original,saved in zip(rows,saved_rows[1:]):
            for key,value in zip(headers,saved):
                if (not isinstance(value,(int,float)) or not math.isfinite(value)
                        or not math.isclose(value,float(original[key]),rel_tol=1e-12,abs_tol=1e-12)):
                    raise ValueError('工作簿与CSV数值不一致：'+key)
    finally:book.close()
    mesh=json.loads((FLUENT/'results_analysis/mesh_summary.json').read_text(encoding='utf-8'))
    for item in mesh['meshes']:
        if item['status']!='PASS' or item['min_cell_volume_mm3']<=0 or set(item['wall_zones'])!=set(WALLS):
            raise ValueError('网格质量未通过')
        if not (FLUENT/item['mesh']).is_file():raise FileNotFoundError(item['mesh'])
        summary['meshes']+=1
    journals=list(FLUENT.glob('*/**/prepared_journals/*.jou'))
    if len(journals)!=480 or summary['meshes']!=64:raise ValueError('网格或journal数量不符')
    for path in journals:
        reports=[l for l in path.read_text(encoding='utf-8').splitlines() if '/solve/report-definitions/add' in l]
        if len(reports)!=6 or any('"'+w+'"' not in line for line in reports for w in WALLS):
            raise ValueError('12壁面报告遗漏：'+str(path))
    summary['prepared_journals']=len(journals)
    for name in ('run_fluent_batch.py','watch_and_launch_fluent.py','run_ma37b_rt_node_worker.py'):
        source=(FLUENT/name).read_text(encoding='utf-8')
        ast.parse(source,feature_version=(3,8))
        if '.is_relative_to(' in source or 'missing_ok=' in source:
            raise ValueError('远端脚本存在Python3.9+接口：'+name)
    subprocess.run([sys.executable,'-B','-X','utf8',str(FLUENT/'run_fluent_batch.py'),'--all-mach','--check'],check=True)
    subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/'deploy_ma37b_rt_base_fluent_3nodes.py'),'--dry-run'],check=True)
    summary.update(status='LOCAL_CALCULATIONS_AND_FLUENT_PACKAGE_CHECKED',fluent_cases=480,
                   cbaero_total=1586,remote_ssh='NOT_PERFORMED',python38_ast='PASS',workbook_csv_match='PASS',
                   fastpanel_use='CY_Cl_Cn_beta_increment_only',fastpanel_longitudinal='NOT_ADOPTED')
    save(ROOT/'results_analysis/local_delivery_summary.json',summary)
    descriptions('本地1586项目、61结构、64网格及480例Fluent输入全部核验通过')
    return summary


def export_workbook():
    rows=json.loads((ROOT/'results_analysis/model_coefficients.json').read_text(encoding='utf-8'))
    with (ROOT/'results_analysis/structure_mass_properties.csv').open(encoding='utf-8-sig',newline='') as stream:
        mass=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    payload=ROOT/'results_analysis/workbook_tables.json'
    save(payload,dict(tables=[dict(name='模型系数',rows=rows),dict(name='结构质量',rows=mass)]))
    dependencies=Path(os.environ.get('USERPROFILE','C:/Users/PC'))/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node'
    module=dependencies/'node_modules/@oai/artifact-tool/dist/artifact_tool.mjs'
    # 安装版入口由公开package.json的exports提供，不读取包内部实现。
    package=json.loads((dependencies/'node_modules/@oai/artifact-tool/package.json').read_text(encoding='utf-8'))
    entry=package.get('exports',{}).get('.',{})
    if isinstance(entry,dict):entry=entry.get('import',entry.get('default'))
    if isinstance(entry,dict):entry=entry.get('default')
    if isinstance(entry,str):module=dependencies/'node_modules/@oai/artifact-tool'/entry
    node=dependencies/'bin/node.exe'
    if not node.is_file():node=Path(shutil.which('node'))
    subprocess.run([str(node),str(HERE/'ma37b_rt_coefficients_workbook.mjs'),str(module),str(payload),
                    str(DATA/'MA37B_RT_Base_AeroCoefficients.xlsx')],check=True)
    payload.unlink()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('geometry','mass','zero','reference','delta','fastpanel','coefficients','fluent','all','check'))
    p.add_argument('--run',action='store_true',help='授权运行本地外部程序；reference/coefficients/check只读取')
    p.add_argument('--cbaero-workers',type=int,default=8,help='独立CBAERO进程数，1至16')
    p.add_argument('--structure-workers',type=int,default=4,help='结构积分进程数，1至16')
    p.add_argument('--solver-timeout',type=float,default=3600.,help='每项目CBAERO总超时秒')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if (not 1<=args.cbaero_workers<=16 or not 1<=args.structure_workers<=16
            or not math.isfinite(args.solver_timeout) or args.solver_timeout<=0):
        raise ValueError('进程数/超时超出范围')
    if args.stage in ('geometry','all'):
        if not args.run:
            print('61组Zero Sculptor；加--run实际生成');return 0
        prepare_geometry()
    if args.stage in ('mass','all'):
        prepare_mass(args.structure_workers)
    if args.stage in ('zero','all'):
        prepare_cbaero()
        if args.run:run_cbaero(ROOT,args.cbaero_workers,args.solver_timeout)
    if args.stage in ('reference','all'):extract_zero()
    if args.stage in ('delta','all'):
        if not args.run:
            print('244组Delta Sculptor、1220项目；加--run实际生成/求解');return 0
        prepare_geometry(True);prepare_cbaero(True)
        run_cbaero(DELTA,args.cbaero_workers,args.solver_timeout)
    if args.stage in ('fastpanel','all'):
        prepare_fastpanel()
        if args.run:run_cbaero(FAST,args.cbaero_workers,args.solver_timeout)
    descriptions()
    if args.stage in ('coefficients','all'):
        finish_coefficients()
        export_workbook()
    if args.stage in ('fluent','all'):
        from ma37b_rt_fluent_package import prepare
        prepare(args.run)
    if args.stage in ('check','all'):
        check_local()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
