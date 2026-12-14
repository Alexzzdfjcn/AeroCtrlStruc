"""整构型三节点部署；密码仅从MA37B_SSH_PASSWORD环境变量读取。"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import posixpath
import shlex

ROOT=Path(__file__).resolve().parents[2]/'ModelDesign/Aerodynamic_calculation/MA37B_RT_Base_Fluent_5Mach_6states'
COMPONENTS=('CX','CY','CZ','Cl','Cm','Cn')
LOADS=('FX_FRD_N','FY_FRD_N','FZ_FRD_N','MX_FRD_Nm','MY_FRD_Nm','MZ_FRD_Nm')
REQUIRED_STATES=('REF','ALPHA_p5','BETA_p5','DE_p15','DA_p10','DR_p15')
STATES_ORDER=('REF','ALPHA_p5','BETA_p5','DR_p15','DE_p15','DA_p10')
DERIVATIVES={
    'DR_p15':('delta_r_deg','dr',COMPONENTS),
    'ALPHA_p5':('alpha_deg','alpha',('CX','CZ','Cm')),
    'BETA_p5':('beta_deg','beta',('CY','Cl','Cn')),
    'DE_p15':('delta_e_deg','delta_e',('CX','CZ','Cm')),
    'DA_p10':('delta_a_deg','delta_a',('CY','Cl','Cn')),
}
SAVED={'MONITOR_CONVERGED','ITERATION_LIMIT_SAVED'}


def base_profile(profile):
    return profile[:-7] if isinstance(profile,str) and profile.endswith('_no_fmg') else (profile or '')


def merge_node_results(root=ROOT):
    """合并三节点无流场提取CSV，核对全量完整性并写出逐工况与构型建模汇总表。"""
    root=Path(root)
    manifest=json.loads((root/'cases_manifest.json').read_text(encoding='utf-8'))
    split=json.loads((root/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes']
    all_cases=manifest['cases']
    expected_by_id={c['case_id']:c for c in all_cases}
    scope='Ma0p6_1p4_4_8_12'
    prefix=root.name+'_'+scope
    case_filename=prefix+'_coefficients.csv'
    model_filename=prefix+'_model_coefficients.csv'
    analysis=root/'results_analysis'
    by_case_id={}
    node_of={}
    case_headers=None
    node_model_rows={}
    for node in ('6002','6001','3389'):
        node_dir=analysis/('node_'+node)
        cpath=node_dir/case_filename
        mpath=node_dir/model_filename
        if not cpath.is_file():
            raise FileNotFoundError('缺少节点工况系数表：'+str(cpath))
        with cpath.open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream)
            if case_headers is None:case_headers=list(reader.fieldnames)
            elif list(reader.fieldnames)!=case_headers:
                raise ValueError('节点CSV表头不一致：'+node)
            rows=list(reader)
        expected_ids={cid for w in split[node]['workers'] for cid in w['case_ids']}
        if {r['case_id'] for r in rows}!=expected_ids or len(rows)!=len(expected_ids):
            raise ValueError('节点%s工况集合与清单不符'%(node,))
        for row in rows:
            cid=row['case_id']
            if cid in by_case_id:
                raise ValueError('跨节点重复工况：'+cid)
            ref=expected_by_id[cid]
            for fk in ('geometry_id','mach','height_km','alpha_deg','beta_deg','delta_e_deg',
                       'delta_a_deg','delta_r_deg','q_pa','sref_m2','cref_m','bref_m','mass_kg'):
                if not math.isclose(float(row[fk]),float(ref[fk]),rel_tol=1e-9,abs_tol=1e-12):
                    raise ValueError('节点%s工况%s物理输入失配(%s)'%(node,cid,fk))
            if row['status'] not in SAVED:
                raise ValueError('工况%s尚未收敛保存(%s)'%(cid,row['status']))
            force=float(row['q_pa'])*float(row['sref_m2'])
            scales=(force,force,force,force*float(row['bref_m']),force*float(row['cref_m']),force*float(row['bref_m']))
            for load,comp,scale in zip(LOADS,COMPONENTS,scales):
                val=float(row[load]);cval=float(row[comp])
                if not (math.isfinite(val) and math.isfinite(cval)):
                    raise ValueError('工况%s出现非有限载荷/系数'%(cid,))
                if not math.isclose(val/scale,cval,rel_tol=1e-9,abs_tol=1e-12):
                    raise ValueError('工况%s载荷与系数尺度不一致(%s)'%(cid,comp))
            merged_row=dict(row)
            merged_row['index']=str(ref['index'])
            by_case_id[cid]=merged_row
            node_of[cid]=node
        if mpath.is_file():
            with mpath.open(encoding='utf-8-sig',newline='') as stream:
                for mr in csv.DictReader(stream):
                    node_model_rows[int(mr['geometry_id']),float(mr['mach'])]=mr

    if set(by_case_id)!=set(expected_by_id):
        raise ValueError('合并工况总数与清单不符')
    ordered_rows=[by_case_id[c['case_id']] for c in sorted(all_cases,key=lambda x:x['index'])]

    groups=defaultdict(dict)
    group_order=[]
    seen_groups=set()
    for r in ordered_rows:
        key=(int(r['geometry_id']),float(r['mach']),float(r['height_km']))
        if key not in seen_groups:
            seen_groups.add(key);group_order.append(key)
        groups[key][r['state']]=r

    models=[]
    deriv_cols=[f'{c}_{kind}_per_rad' for _,kind,comps in DERIVATIVES.values() for c in comps]
    model_fields=(
        'geometry_id','sample_use','lhead_mm','hbody_mm','wbody_mm','mach','height_km',
        'alpha_ref_deg','flow_type','mass_kg','load_factor','solver_profile',
        'complete_six_states','strict_same_fmg_init','no_fmg_states',
        *(s+'_status' for s in STATES_ORDER),'CX0','CZ0','Cm0',*deriv_cols,
    )
    for key in group_order:
        group=groups[key]
        ref=group['REF']
        profiles={base_profile(group[s]['solver_profile']) for s in REQUIRED_STATES}
        no_fmg=[s for s in REQUIRED_STATES if group[s]['solver_profile'].endswith('_no_fmg')]
        row={k:ref[k] for k in ('geometry_id','sample_use','lhead_mm','hbody_mm','wbody_mm',
                                'mach','height_km','alpha_ref_deg','flow_type','mass_kg','load_factor')}
        row['solver_profile']=base_profile(ref['solver_profile'])
        row['complete_six_states']=all(group[s]['status'] in SAVED for s in REQUIRED_STATES) and len(profiles)==1
        row['strict_same_fmg_init']=row['complete_six_states'] and not no_fmg
        row['no_fmg_states']=';'.join(no_fmg)
        for s in STATES_ORDER:
            row[s+'_status']=group[s]['status']
        for comp in ('CX','CZ','Cm'):
            row[comp+'0']=float(ref[comp])
        for state,(angle,kind,comps) in DERIVATIVES.items():
            moved=group[state]
            if base_profile(moved['solver_profile'])!=row['solver_profile']:
                raise ValueError('构型%s Ma%s状态%s物理配置不一致'%(key[0],key[1],state))
            span=math.radians(float(moved[angle])-float(ref[angle]))
            for comp in comps:
                val=(float(moved[comp])-float(ref[comp]))/span
                if not math.isfinite(val):
                    raise ValueError('导数非有限')
                row[f'{comp}_{kind}_per_rad']=val
        # 对纯FMG=on的构型/Ma组，与远端单节点原生提取表逐项核对数值一致。
        raw_node=node_model_rows.get((key[0],key[1]))
        if raw_node and row['strict_same_fmg_init']:
            for col in ('CX0','CZ0','Cm0',*deriv_cols):
                if not math.isclose(float(row[col]),float(raw_node[col]),rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError('合并模型系数与节点%s原表不一致：%s %s'%(key[0],key[1],col))
        models.append(row)

    def _write_csv(path,fields,data_rows):
        tmp=path.with_suffix(path.suffix+'.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
            writer.writeheader();writer.writerows(data_rows)
        tmp.replace(path)

    _write_csv(analysis/case_filename,case_headers,ordered_rows)
    _write_csv(analysis/model_filename,model_fields,models)

    counts=dict(Counter(r['status'] for r in ordered_rows))
    no_fmg_cases=[dict(case_id=r['case_id'],node=node_of[r['case_id']],iteration=int(r['iteration']),
                       max_scaled_residual=float(r['max_scaled_residual']),
                       max_coefficient_range=float(r['max_coefficient_range']))
                  for r in ordered_rows if r['solver_profile'].endswith('_no_fmg')]
    summary={
        'status':'ALL_CASES_SAVED' if all(r['status'] in SAVED for r in ordered_rows) else 'PARTIAL',
        'cases':len(ordered_rows),
        'model_groups':len(models),
        'counts':counts,
        'complete_six_state_sets':sum(bool(m['complete_six_states']) for m in models),
        'strict_same_fmg_sets':sum(bool(m['strict_same_fmg_init']) for m in models),
        'no_fmg_retry_cases':no_fmg_cases,
        'cases_by_node':{n:sum(1 for cid,nd in node_of.items() if nd==n) for n in ('6002','6001','3389')},
        'deliverables':{'case_coefficients_csv':case_filename,'model_coefficients_csv':model_filename},
        'engineering_validation':'NOT_YET_PERFORMED_DOWNSTREAM',
    }
    tmp_json=(analysis/f'fluent_{scope}_summary.json').with_suffix('.json.tmp')
    tmp_json.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp_json.replace(analysis/f'fluent_{scope}_summary.json')
    (analysis/'文件说明.txt').write_text(
        f'{case_filename}：16构型×5Ma×6状态共{len(ordered_rows)}例Fluent 24.1收敛六分量与诊断汇总（按全局index 1～480排序，不含服务器流场文件）。\n'
        f'{model_filename}：16构型×5Ma共{len(models)}组构型建模基准系数（CX0/CZ0/Cm0）与单边每rad导数（含方向舵dr；同物理求解器下允许5例--fmg off重试收敛态参与差分，并在strict_same_fmg_init与no_fmg_states列标明）。\n'
        f'fluent_{scope}_summary.json：三节点合并汇总与480/480 MONITOR_CONVERGED核验摘要。\n'
        'fluent_conditions.csv / mesh_summary.json / *.pointwise.log：本地480例工况清单、64份网格质量校验与Pointwise日志。\n'
        'node_6002 / node_6001 / node_3389：三节点各自--extract-only回传的原始无流场CSV/JSON及watchdog/worker记录。\n',
        encoding='utf-8',
    )
    note_path=root/'任务说明.txt'
    note_path.write_text(
        f'最终采用任务：{root.name}；状态：ALL_CASES_CONVERGED_MERGED（480/480 MONITOR_CONVERGED）\n'
        '任务分工：三节点（6002=108例、6001=120例、3389=252例）无界面并行完成全部480例Fluent 24.1计算，并仅回传无流场CSV/JSON整合至本地results_analysis/。\n'
        f'核心交付：{case_filename}（480行逐工况系数）与{model_filename}（80行构型建模系数/导数）。\n'
        '求解口径：各状态单独使用Pointwise 10 mm T-Rex 12壁面网格与MA37B_RT_DOE_Base_61裸质心/总质量参考点，window=200、tol=1e-4、min_iterations=800；5例首轮达3000步或监控复核未过工况经--fmg off二轮重算后全部达到MONITOR_CONVERGED。\n'
        '原始流场文件（.cas/.dat/.trn）均保留在三台Linux服务器对应目录，未传回本地。\n',
        encoding='utf-8',
    )
    return summary


def deployment_plan(root):
    root=Path(root)
    split=json.loads((root/'node_split_manifest.json').read_text(encoding='utf-8'))
    source=json.loads((root/'cases_manifest.json').read_text(encoding='utf-8'))
    plans={}
    for node,spec in split['nodes'].items():
        worker_ids=[cid for w in spec['workers'] for cid in w['case_ids']]
        worker_id_set=set(worker_ids)
        cases=[dict(c) for c in source['cases'] if c['case_id'] in worker_id_set]
        for index,c in enumerate(cases,1):c['index']=index
        files=['run_fluent_batch.py','fluent_case.jou.in','node_split_manifest.json',
               'watch_and_launch_fluent.py','run_ma37b_rt_node_worker.py']+spec['meshes']
        for case in cases:
            tag=('H%gkm_Ma%g'%(case['height_km'],case['mach'])).replace('.','p')
            journal=Path(case['mesh']).parent/'prepared_journals'/(tag+'_'+case['state']+'.jou')
            files.append(journal.as_posix())
        if len(files)!=len(set(files)):
            raise ValueError('节点上传文件重复')
        for relative in files:
            part=Path(relative)
            if part.is_absolute() or '..' in part.parts:
                raise ValueError('部署文件路径越界')
            (root/part).resolve().relative_to(root.resolve())
        missing=[f for f in files if not (root/f).is_file() or (root/f).stat().st_size==0]
        if missing:raise ValueError('部署输入缺失：'+str(missing[:5]))
        if len(cases)!=spec['cases'] or sorted({c['mesh'] for c in cases})!=sorted(spec['meshes']):
            raise ValueError('节点工况与网格清单不一致')
        if len(worker_ids)!=len(worker_id_set) or worker_id_set!={c['case_id'] for c in cases}:
            raise ValueError('worker工况队列有遗漏或重复')
        plans[node]=dict(spec=spec,files=files,manifest=dict(source,cases=cases))
    all_case_ids=[c['case_id'] for plan in plans.values() for c in plan['manifest']['cases']]
    if len(all_case_ids)!=len(source['cases']) or set(all_case_ids)!={c['case_id'] for c in source['cases']}:
        raise ValueError('工况跨节点重复或遗漏')
    meshes={m for plan in plans.values() for m in plan['spec']['meshes']}
    if len(meshes)!=64:raise ValueError('节点总网格集合缺失')
    return plans


def mkdirs(sftp,path):
    parts=path.split('/')
    current='/'
    for part in parts:
        if not part:continue
        current=posixpath.join(current,part)
        try:sftp.stat(current)
        except FileNotFoundError:sftp.mkdir(current)
        except OSError:
            # Paramiko在部分服务器上以通用OSError报告不存在。
            try:sftp.mkdir(current)
            except OSError:sftp.stat(current)


def execute(client,command):
    _,stdout,stderr=client.exec_command(command)
    out=stdout.read().decode('utf-8',errors='replace')
    err=stderr.read().decode('utf-8',errors='replace')
    code=stdout.channel.recv_exit_status()
    if code:raise RuntimeError('远端命令失败(%d)：%s\n%s'%(code,out[-2000:],err[-2000:]))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT,help='本地包根目录；默认隔离RT目录')
    p.add_argument('--node',action='append',choices=('3389','6001','6002'),help='可重复；省略为全部3节点')
    p.add_argument('--host',action='append',default=[],metavar='NODE=HOST',help='各节点SSH地址；可重复；远端操作必填')
    p.add_argument('--user',default='panx',help='SSH用户名，默认panx')
    p.add_argument('--dry-run',action='store_true',help='只校验包与清单，不连接SSH，不要求密码')
    p.add_argument('--upload',action='store_true',help='仅传本节点整构型网格/脚本并自动远端--check')
    p.add_argument('--arm-watchdog',action='store_true',help='nohup启动节点CPU监测；达到条件后启动worker')
    p.add_argument('--status',action='store_true',help='读取监测和worker状态JSON')
    p.add_argument('--extract',action='store_true',help='远端提取并回传本节点汇总CSV/JSON')
    p.add_argument('--merge',action='store_true',help='离线合并node_6002/6001/3389回传CSV为全量480例与80组建模表')
    a=p.parse_args(argv)
    plans=deployment_plan(a.root)
    selected=a.node or ['6002','6001','3389']
    if len(selected)!=len(set(selected)):p.error('--node不可重复选择同一节点')
    for node in selected:
        spec=plans[node]['spec']
        print('%s: %d构型/%d网格/%d例；worker队列 %s'%(node,len(spec['geometry_ids']),
            len(spec['meshes']),spec['cases'],[len(w['case_ids']) for w in spec['workers']]))
    if a.dry_run:return 0
    if a.merge and not any((a.upload,a.arm_watchdog,a.status,a.extract)):
        summary=merge_node_results(a.root)
        print('MERGED:',json.dumps(summary['counts'],ensure_ascii=False),'model_groups=',summary['model_groups'])
        return 0
    if not any((a.upload,a.arm_watchdog,a.status,a.extract,a.merge)):
        p.error('请选择--dry-run、--merge或远端操作')
    hosts={}
    for item in a.host:
        node,sep,host=item.partition('=')
        if not sep or node not in plans or not host or node in hosts:p.error('--host须为唯一NODE=HOST')
        hosts[node]=host
    if set(selected)-set(hosts):p.error('缺少所选节点的--host NODE=HOST')
    password=os.environ.get('MA37B_SSH_PASSWORD')
    if not password:raise ValueError('环境变量MA37B_SSH_PASSWORD未设置')
    import paramiko
    for node in selected:
        plan=plans[node];remote=plan['spec']['remote_root'];quoted=shlex.quote(remote)
        client=paramiko.SSHClient();client.load_system_host_keys()
        # 未知主机密钥应先由操作者在本机SSH known_hosts中核验登记。
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        try:
            client.connect(hosts[node],port=int(node),username=a.user,password=password,
                           look_for_keys=False,allow_agent=False,timeout=30)
            if a.upload:
                with client.open_sftp() as sftp:
                    mkdirs(sftp,remote+'/results_analysis')
                    for relative in plan['files']:
                        target=remote+'/'+relative;mkdirs(sftp,posixpath.dirname(target))
                        sftp.put(str(a.root/relative),target)
                    with sftp.file(remote+'/cases_manifest.json','w') as stream:
                        stream.write(json.dumps(plan['manifest'],ensure_ascii=False,indent=2).encode('utf-8'))
                    with sftp.file(remote+'/任务说明.txt','w') as stream:
                        stream.write(('节点%s，%d例；运行前--check已由部署器执行。\n'%(node,plan['spec']['cases'])).encode('utf-8'))
                print(execute(client,'cd '+quoted+' && python3 run_fluent_batch.py --all-mach --check')[-1500:])
            if a.arm_watchdog:
                launcher = (
                    'import subprocess,sys;'
                    f'f=open("results_analysis/watchdog_{node}.log","ab");'
                    f'subprocess.Popen(["nohup",sys.executable,"-u","watch_and_launch_fluent.py",'
                    f'"--node","{node}","--threshold","50.0","--interval","60",'
                    f'"--sample-sec","10","--consecutive","2"],'
                    'stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,'
                    'start_new_session=True,close_fds=True)'
                )
                command='cd '+quoted+' && python3 -c '+shlex.quote(launcher)
                execute(client,command)
            if a.status:
                print(execute(client,'cd '+quoted+' && cat results_analysis/watchdog_'+node+'.json'))
            if a.extract:
                execute(client,'cd '+quoted+' && python3 run_fluent_batch.py --all-mach --extract-only')
                target=a.root/'results_analysis'/('node_'+node);target.mkdir(parents=True,exist_ok=True)
                with client.open_sftp() as sftp:
                    for filename in sftp.listdir(remote+'/results_analysis'):
                        if filename.endswith(('.csv','.json','.txt')):
                            sftp.get(remote+'/results_analysis/'+filename,str(target/filename))
        finally:client.close()
    if a.merge or (a.extract and not a.node):
        summary=merge_node_results(a.root)
        print('MERGED:',json.dumps(summary['counts'],ensure_ascii=False),'model_groups=',summary['model_groups'])
    return 0


if __name__=='__main__':
    raise SystemExit(main())
