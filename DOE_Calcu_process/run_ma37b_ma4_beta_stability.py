"""3389双算例隔离重算：88线程、GUI和六系数曲线；默认仅检查。"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT.parent
BINARY = '/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent'
CASES = ('MA37B_Fluent_40_Ma4_BETA_p5', 'MA37B_Fluent_60_Ma4_BETA_p5')
NPROC = 88
PROFILES = {'staged': dict(cfl_max=12., transition=0, minimum=1300),
            'conservative': dict(cfl_max=5., transition=500, minimum=1800)}
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'


def load_batch(source_root=SOURCE_ROOT):
    spec = importlib.util.spec_from_file_location('ma4_trial_batch', source_root/'run_fluent_batch.py')
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    return batch


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def mesh_measurements(text, label):
    match = re.search(r'^MA37B_MESH_'+label+r'_BEGIN\s*$(.*?)^MA37B_MESH_'+label+r'_END\s*$', text, re.M|re.S)
    if not match:
        raise ValueError('缺少网格检查区段：'+label)
    volumes = re.findall(r'minimum volume \(m3\):\s*('+NUMBER+')', match[1])
    qualities = re.findall(r'Minimum Orthogonal Quality\s*=\s*('+NUMBER+')', match[1])
    if not volumes or not qualities:
        raise ValueError('网格最小体积或正交质量缺失')
    out = dict(minimum_volume_m3=float(volumes[-1]), minimum_orthogonal_quality=float(qualities[-1]))
    if not all(math.isfinite(v) and v > 0 for v in out.values()):
        raise ValueError('网格体积或质量非正/不有限')
    return out


def repair_accepted(before, after):
    return (after['minimum_orthogonal_quality'] > before['minimum_orthogonal_quality'] and
            after['minimum_volume_m3'] >= before['minimum_volume_m3'])



def lsq_readback(path):
    data=path.read_bytes()
    return (bool(re.search(rb'(?m)^\(recon/cell-lsq\?\s+#t\)',data)) and
            bool(re.search(rb'(?m)^\(recon/node-lsq\?\s+#f\)',data)))


def mark(text):
    return '(begin (newline) (display "'+text+'") (newline))'


def mesh_journal():
    lines = ['/file/set-tui-version "24.1"', '/file/start-transcript "mesh_check.trn"',
             '/file/read-case "input_mesh.cas"', '/mesh/scale 0.001 0.001 0.001',
             mark('MA37B_MESH_BEFORE_BEGIN'), '/mesh/check', '/mesh/quality',
             mark('MA37B_MESH_BEFORE_END'), '/mesh/repair-improve/allow-repair-at-boundaries no',
             '/mesh/repair-improve/improve-quality', mark('MA37B_MESH_AFTER_BEGIN'),
             '/mesh/check', '/mesh/quality', mark('MA37B_MESH_AFTER_END'),
             '/define/models/solver/density-based-implicit yes', '/define/models/energy yes',
             '/define/models/viscous/spalart-allmaras yes', '/define/materials/change-create air air yes ideal-gas no no yes sutherland three-coefficient-method 1.716e-05 273.11 110.56 no no no', '/solve/set/gradient-scheme no yes',
             '/solve/set/warped-face-gradient-correction/enable? yes no',
             '/file/cff-files? no', '/file/binary-files? yes', '/file/write-case "repaired.cas"', '/exit yes']
    return '\n'.join(lines)+'\n'


def make_journal(batch, case, settings, template, profile, repaired):
    controls = PROFILES[profile]
    prefix = template[:template.index('/mesh/scale')]
    prefix += ('' if repaired else '/mesh/scale 0.001 0.001 0.001\n')
    prefix += '/mesh/check\n/mesh/quality\n'
    prefix += template[template.index('/define/models/solver'):template.index('/solve/set/flux-type')]
    monitoring = template[template.index('; Keep the reference targets'):template.index("(rpsetvar 'hyb-init/niter")]
    logger = template[template.index('(define (ma37b-log-cfl'):template.index('/solve/iterate @ITERATIONS@')]
    logger = logger.replace('MA37B_CFL ', 'MA37B_RP_CFL ')
    logger = logger.replace('(rpgetvar \'cfl-number)))', '(rpgetvar \'cfl-number)))\n  (newline)\n  (display (format #f "MA37B_ACTUAL_CFL ~a " step))\n  (ti-get-courant-number)')
    first = """/solve/set/flux-type 1
/solve/set/gradient-scheme no yes
(if (not (and (rpgetvar 'recon/cell-lsq?) (not (rpgetvar 'recon/node-lsq?))))
    (error "MA37B Least-Squares Cell-Based was not applied"))
(begin (newline) (display "MA37B_GRADIENT_READY Least-Squares Cell-Based") (newline))
/solve/set/warped-face-gradient-correction/enable? yes no
/solve/set/discretization-scheme/amg-c 0
/solve/set/discretization-scheme/nut 0
/solve/set/courant-number 0.5
/solve/set/advanced/explicit-under-relaxation-value 0.25
/solve/set/under-relaxation/nut 0.4
/solve/set/under-relaxation/turb-viscosity 0.8
(rpsetvar 'nut/enh-wall-treatment? #t)
(rpsetvar 'solid/relax 0.8)
/solve/set/high-speed-numerics/enable? yes
(rpsetvar 'cpld/sol-steering? #f)
(rpsetvar 'fmg-init/enable? #f)
(rpsetvar 'cpld/sol-steering/use-fmg? #f)
(rpsetvar 'cpld/sol-steering/fmg-init-needed? #f)
(rpsetvar 'hyb-init/niter 20)
(rpsetvar 'hyb-init/residual-tolerance '(1e-6 1e-6))
(rpsetvar 'hyb-init/turb-domain-averaged? #t)
"""
    first += monitoring+'/solve/initialize/hyb-initialization\n'+logger
    first += mark('MA37B_FMG_ENABLED #f')+'\n'+mark('MA37B_PHASE FIRST_ORDER 0')+'\n'
    first += '/solve/iterate 150\n/solve/set/courant-number 1.0\n/solve/iterate 150\n/solve/set/courant-number 2.0\n/solve/iterate 200\n'
    first += mark('MA37B_WARMUP_DONE 500')+'\n'
    second = """/solve/set/discretization-scheme/amg-c 1
/solve/set/discretization-scheme/nut 1
(define (ma37b-set-control setting)
  (rpsetvar (car setting) (cdr setting))
  (if (not (equal? (rpgetvar (car setting)) (cdr setting)))
      (error "MA37B could not set Fluent control" (car setting))))
(define ma37b-steering-settings
  '((cpld/sol-steering/flow-type . "hypersonic")
    (cpld/sol-steering/default? . #f)
    (cpld/sol-steering/init-phase . 100)
    (cpld/sol-steering/pre-iters . 100)
    (cpld/sol-steering/upd-iters . 40)
    (cpld/sol-steering/cfl-start . 1.0)
    (cpld/sol-steering/cfl-max . @TRIAL_CFL_MAX@)
    (cpld/sol-steering/cfl-cutoff-limit-activate? . #t)
    (cpld/sol-steering/cfl-outerloop-redux . 0.5)
    (cpld/sol-steering/resd-drop . 0.0005)
    (cpld/sol-steering/verbosity? . #t)
    (cpld/rdq . 0.25)
    (first-to-second-order-blending . @TRIAL_BLEND@)
    (fmg-init/enable? . #f)
    (cpld/sol-steering/use-fmg? . #f)
    (cpld/sol-steering? . #t)
    (cpld/sol-steering/fmg-init-needed? . #f)))
(for-each ma37b-set-control ma37b-steering-settings)
"""
    second = second.replace('@TRIAL_CFL_MAX@', str(controls['cfl_max'])).replace('@TRIAL_BLEND@', '0.5' if controls['transition'] else '1.0')
    second += mark('MA37B_STEERING_READY hypersonic')+'\n'
    second += mark('MA37B_STEERING_CFL_CAP '+str(controls['cfl_max']))+'\n'
    if controls['transition']:
        second += mark('MA37B_PHASE BLEND_HALF 500')+'\n/solve/iterate 500\n'
        second += "(ma37b-set-control '(first-to-second-order-blending . 1.0))\n"
    final_start = 500+controls['transition']
    second += mark('MA37B_FINAL_ORDER_BEGIN '+str(final_start))+'\n/solve/iterate '+str(3000-final_start)+'\n'
    tail = template[template.index('/solve/execute-commands/disable ma37b-monitor'):]
    text = batch.make_journal(case, settings, prefix+first+second+tail, gui='on', plot_coefficients='on', plot_every=20)
    if re.search(r'@[A-Z_0-9]+@', text):
        raise ValueError('Journal仍有未替换占位符')
    return text


def native_cfl(text):
    values = []
    for line in text.splitlines():
        sample = re.fullmatch(r'\s*MA37B_ACTUAL_CFL\s+\d+\s+Courant number\s*:\s*('+NUMBER+r')\s*', line, re.I)
        if sample:
            values.append(float(sample[1]))
        elif 'Solution steering:' in line and re.search(r'courant|\bcfl\b', line, re.I):
            match = re.search(r'(?:\bto\b|=)\s*('+NUMBER+r')\s*$', line, re.I)
            if match:
                values.append(float(match[1]))
    return values


def acceptance(batch, text, case, settings, iteration, rows):
    warm = re.search(r'^MA37B_WARMUP_DONE 500\s*$', text, re.M)
    final = re.search(r'^MA37B_FINAL_ORDER_BEGIN (\d+)\s*$', text, re.M)
    residuals = {int(step): tuple(float(x) for x in block.split()) for step,block in batch.RESIDUAL.findall(text)}
    events = [];step = 0
    for line in text.splitlines():
        row = batch.RESIDUAL.match(line)
        if row:step=int(row[1])
        match = re.search(r'(Temperature|Absolute pressure) solution-limit\s+('+NUMBER+')', line)
        if match:
            value=float(match[2]);kind='temperature' if match[1]=='Temperature' else 'pressure'
            events.append(dict(step=step,kind=kind,value=value,cells=0))
        limited=re.search(r'turbulent viscosity limited.*?in\s+(\d+)\s+cells', line, re.I)
        if limited:events.append(dict(step=step,kind='viscosity',value=1e5,cells=int(limited[1])))
        if re.search(r'Divergence detected', line, re.I):events.append(dict(step=step,kind='divergence',value=0,cells=0))
    phase2=[e for e in events if e['step']>=500]
    warm_end=[e for e in events if 300<=e['step']<500]
    violations=[e for e in phase2 if e['kind'] in ('temperature','pressure','divergence') or e['cells']>9]
    warm_violations=[e for e in warm_end if e['kind'] in ('temperature','pressure')]
    tail=[residuals.get(i) for i in range(iteration-settings['window']+1,iteration+1)]
    residual_max=max((max(v) for v in tail if v),default=None)
    residual_ok=all(v and all(math.isfinite(x) and x<=1e-4 for x in v) for v in tail)
    cfl=native_cfl(text);cap=settings['trial_cfl_max']
    history = {int(step): float(value) for step,value in re.findall(r'^\s*MA37B_ACTUAL_CFL\s+(\d+)\s+Courant number\s*:\s*('+NUMBER+r')\s*$', text, re.M|re.I)}
    expected = set(range(settings['check_every'],iteration+1,settings['check_every']))
    cfl_ok=bool(expected) and expected<=history.keys() and all(math.isfinite(v) and 0<v<=cap+1e-8 for v in cfl)
    stage_ok=bool(warm and final and iteration>=settings['min_iterations'])
    ranges=batch.window_ranges(rows,iteration,settings['window'],batch.coeff_scales(case))
    coefficient_ok=ranges is not None and max(ranges)<=settings['tol']
    passed=stage_ok and residual_ok and cfl_ok and coefficient_ok and not violations and not warm_violations
    return dict(accepted=bool(passed),coefficient_window_passed=coefficient_ok,coefficient_window_max=max(ranges) if ranges else None,final_order_started=int(final[1]) if final else None,
                residual_window_max=residual_max,residual_window_passed=bool(residual_ok),
                warmup_end_limit_events=len(warm_violations),second_stage_violation_events=len(violations),
                native_cfl_samples=len(cfl),native_cfl_min=min(cfl,default=None),native_cfl_max=max(cfl,default=None),
                native_cfl_passed=cfl_ok,stage_passed=stage_ok)


def preflight(batch, case):
    work=ROOT/'mesh_check'/case['case_id'];work.mkdir(parents=True,exist_ok=True)
    result=work/'mesh_result.json';source=batch.mesh_path(case);original=digest(source)
    if result.exists():
        value=batch.read_json(result)
        if value['source_unchanged'] and (not value['repair_accepted'] or (work/'repaired.cas').is_file()):
            return value,work/'repaired.cas' if value['repair_accepted'] else source
    shutil.copyfile(source,work/'input_mesh.cas');(work/'mesh_check.jou').write_text(mesh_journal(),encoding='utf-8')
    with (work/'mesh_check.log').open('wb') as stream:
        proc=subprocess.Popen([BINARY,'3ddp','-g','-t88','-i','mesh_check.jou'],cwd=str(work),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:proc.wait(timeout=1200)
        finally:
            if proc.poll() is None:batch.stop_solver(proc)
    text=batch.text_file(work/'mesh_check.trn')+'\n'+batch.text_file(work/'mesh_check.log')
    if proc.returncode or batch.FATAL.search(text):raise ValueError('零迭代网格/TUI检查失败：'+str(work))
    if not lsq_readback(work/'repaired.cas'):raise ValueError('原生CAS的Least-Squares设置未确认')
    before=mesh_measurements(text,'BEFORE');after=mesh_measurements(text,'AFTER');use=repair_accepted(before,after)
    if digest(source)!=original:raise ValueError('来源网格发生改变')
    if not (work/'repaired.cas').is_file():raise ValueError('网格检查未正常结束保存')
    value=dict(before=before,after=after,repair_accepted=use,source_unchanged=True,gradient='Least-Squares Cell-Based',gradient_native_case_verified=True,wfgc_command='enable? yes no')
    batch.write_json(result,value)
    (work/'input_mesh.cas').unlink()
    if not use:(work/'repaired.cas').unlink()
    return value,work/'repaired.cas' if use else source



def install_early_stop(batch, gate):
    code=inspect.getsource(batch.run_solver)
    old='if ranges is not None and max(ranges) <= settings["tol"]:'
    if code.count(old)!=1:raise ValueError('原生早停接口已变化')
    batch.trial_ready=gate
    exec(code.replace(old,old[:-1]+' and trial_ready(native, iteration, rows):'),batch.__dict__)


def apply_adopted_results(root, summary):
    root=Path(root);trial=root/'Ma4_BETA_stability_retry';decision=trial/'results_analysis/adopted_results.json'
    if not decision.exists():return summary
    batch=load_batch(root);adopted=batch.read_json(decision)
    if adopted.get('user_adopted') is not True:return summary
    if adopted.get('case_ids')!=list(CASES):raise ValueError('采用清单必须恰为两个指定算例')
    prefix=root.name+'_Ma0p6_1p4_4_8_12';tables=[]
    for suffix in ('_coefficients.csv','_model_coefficients.csv'):
        path=root/'results_analysis'/(prefix+suffix)
        with path.open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream);tables.append((path,list(reader.fieldnames),list(reader)))
    rows=tables[0][2];models=tables[1][2]
    if len(rows)!=480 or len({r['case_id'] for r in rows})!=480 or len(models)!=80:raise ValueError('采用前汇总规模不符')
    previous=[];previous_models=[]
    for cid in CASES:
        matches=[r for r in rows if r['case_id']==cid]
        if len(matches)!=1:raise ValueError('采用工况缺失或重复：'+cid)
        row=matches[0];work=trial/'staged'/cid;state=batch.read_json(work/batch.RESULT);case=state['case']
        values=batch.monitor_rows(work/batch.REPORT)
        if (state.get('exit_code')!=0 or state.get('iteration')!=3000 or not values or values[-1][0]!=3000 or
                state['status'] not in ('SAVED_NOT_ACCEPTED','MONITOR_CONVERGED')):raise ValueError('采用结果尚未正常保存：'+cid)
        for key in ('geometry_id','mach','height_km','alpha_deg','beta_deg','q_pa','sref_m2','cref_m','bref_m'):
            if not math.isclose(float(row[key]),float(case[key]),rel_tol=1e-9,abs_tol=1e-12):raise ValueError('采用工况输入不匹配：'+key)
        loads=values[-1][1];coefficients=[v/s for v,s in zip(loads,batch.coeff_scales(case))]
        if not all(map(math.isfinite,(*loads,*coefficients))):raise ValueError('采用气动数据非有限')
        previous.append(dict(row))
        for key in ('native_format','stop_reason','iteration','elapsed_seconds','max_scaled_residual','max_coefficient_range'):
            row[key]=state[key]
        row.update(status='ITERATION_LIMIT_SAVED',solver_profile=state['settings']['solver_profile'],
                   min_courant='',max_courant='',monitor_request_iteration='',
                   run_directory=str(work.relative_to(root)).replace('\\','/'),source_reuse=str(work),
                   message='用户采用本次3000步数据；严格收敛未通过，实际CFL历史未确认。')
        row.update(zip(batch.LOADS,loads));row.update(zip(batch.COMPONENTS,coefficients))
        group=[r for r in models if int(r['geometry_id'])==int(case['geometry_id']) and float(r['mach'])==4.]
        refs=[r for r in rows if int(r['geometry_id'])==int(case['geometry_id']) and float(r['mach'])==4. and r['state']=='REF']
        if len(group)!=1 or len(refs)!=1:raise ValueError('采用结果对应的模型组或REF缺失')
        model=group[0];ref=refs[0];previous_models.append(dict(model))
        span=math.radians(float(row['beta_deg'])-float(ref['beta_deg']))
        if not span:raise ValueError('侧滑差分角度为零')
        for component in ('CY','Cl','Cn'):model[component+'_beta_per_rad']=(float(row[component])-float(ref[component]))/span
        model.update(complete_six_states=False,strict_same_fmg_init=False,no_fmg_states='BETA_p5',
                     solver_profile='mixed:'+ref['solver_profile']+';'+row['solver_profile'],source_reuse=str(work))
    adopted.setdefault('previous_coefficients',previous);adopted.setdefault('previous_model_coefficients',previous_models)
    batch.write_json(decision,adopted)
    for path,fields,data in tables:batch.write_csv(path,fields,data)
    summary.update(counts=dict(Counter(r['status'] for r in rows)),
                   complete_six_state_sets=sum(str(r['complete_six_states']).lower()=='true' for r in models),
                   strict_same_fmg_sets=sum(str(r['strict_same_fmg_init']).lower()=='true' for r in models),
                   adopted_results=dict(case_ids=list(CASES),node='3389',iteration=3000,user_adopted=True,
                                        decision=str(decision),strict_convergence_passed=False))
    return summary


def run(case_id, profile):
    batch=load_batch();cases=batch.read_json(ROOT/'cases_manifest.json')['cases'];case=next(c for c in cases if c['case_id']==case_id)
    if case['mach']!=4. or case['beta_deg']!=5.:raise ValueError('仅允许指定Ma4/侧滑5度工况')
    sys.path.insert(0,str(SOURCE_ROOT));from watch_and_launch_fluent import exclusive_lock
    folder=ROOT/'results_analysis';folder.mkdir(exist_ok=True)
    with exclusive_lock(folder/(case_id+'.lock')) as acquired:
        if not acquired:return 0
        work=ROOT/profile/case_id;work.mkdir(parents=True,exist_ok=True)
        if (work/batch.RESULT).exists():
            print('已有独立结果，保留：'+str(work),flush=True);return int(batch.read_json(work/batch.RESULT)['status']!='MONITOR_CONVERGED')
        status=dict(case=case,status='PREPARING',profile=profile,nproc=NPROC,gui='on',plot_coefficients='on',formal_final_order='flow2_nut2')
        batch.write_json(work/'trial_state.json',status)
        try:
            mesh,input_path=preflight(batch,case);status['mesh_check']=mesh
            shutil.copyfile(input_path,work/batch.LOCAL_MESH)
            settings=dict(iterations=3000,min_iterations=PROFILES[profile]['minimum'],window=200,tol=1e-4,check_every=50,tui_version='24.1',fmg='off',trial_cfl_max=PROFILES[profile]['cfl_max'],solver_profile='ma4_beta_'+profile+'_lsq_wfgc_no_fmg')
            status['settings']=settings
            template=(SOURCE_ROOT/batch.TEMPLATE).read_text(encoding='utf-8')
            (work/'run.jou').write_text(make_journal(batch,case,settings,template,profile,mesh['repair_accepted']),encoding='utf-8')
            # 保留原生进程监控与检查点路径，仅为早停增加本任务的严格验收条件。
            install_early_stop(batch,lambda native,step,rows: acceptance(batch,native,case,settings,step,rows)['accepted'])
            old_cfl=batch.check_cfl_history
            def verify_cfl(text,iteration,check_every,checkpoint=False,fmg=False):
                old_cfl(text.replace('MA37B_RP_CFL ','MA37B_CFL '),iteration,check_every,checkpoint=checkpoint,fmg=False)
                actual=native_cfl(text)
                return min(actual,default=None),max(actual,default=None)
            batch.check_cfl_history=verify_cfl
            status.update(status='RUNNING',display=os.environ.get('DISPLAY'));batch.write_json(work/'trial_state.json',status)
            start=time.monotonic();exit_code,transcript,request=batch.run_solver(work,BINARY,NPROC,settings,batch.coeff_scales(case),900,case_id,start,gui='on',monitor_coefficients='all',monitor_every=50)
            status.update(exit_code=exit_code,monitor_request_iteration=request,elapsed_seconds=time.monotonic()-start)
            if exit_code:raise ValueError('Fluent退出码：'+str(exit_code))
            batch.finalize_saved_run(work,status,transcript)
            audit=acceptance(batch,batch.text_file(work/'fluent.trn'),case,settings,status['iteration'],batch.monitor_rows(work/batch.REPORT));status['acceptance']=audit
            status['coefficient_window_status']=status['status']
            status['status']='MONITOR_CONVERGED' if audit['accepted'] and status['status']=='MONITOR_CONVERGED' else 'SAVED_NOT_ACCEPTED'
        except Exception as exc:
            status.update(status='FAILED',message=str(exc))
        batch.write_json(work/batch.RESULT,status);batch.write_json(work/'trial_state.json',status)
        analysis=work/'results_analysis';analysis.mkdir(exist_ok=True);batch.write_json(analysis/'analysis_summary.json',status)
        (analysis/'文件说明.txt').write_text('analysis_summary.json：本算例独立重算的阶段、残差、物理限幅、真实CFL及六系数验收。\n原生Journal、日志、监控与流场位于上一级算例目录。\n',encoding='utf-8')
        print(json.dumps(status,ensure_ascii=False),flush=True)
        return int(status['status']!='MONITOR_CONVERGED')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',required=True,choices=CASES)
    p.add_argument('--profile',choices=tuple(PROFILES),default='staged')
    p.add_argument('--run',action='store_true',help='实际运行；省略时仅验证输入并生成内存中的Journal')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.run:return run(args.case,args.profile)
    batch=load_batch();case=next(c for c in batch.read_json(ROOT/'cases_manifest.json')['cases'] if c['case_id']==args.case)
    settings=dict(iterations=3000,min_iterations=PROFILES[args.profile]['minimum'],window=200,tol=1e-4,check_every=50,tui_version='24.1',fmg='off')
    text=make_journal(batch,case,settings,(SOURCE_ROOT/batch.TEMPLATE).read_text(encoding='utf-8'),args.profile,False)
    if not batch.mesh_path(case).is_file():raise ValueError('原始网格不存在')
    assert len(re.findall(r'/solve/report-plots/add ',text))==6
    print(json.dumps(dict(case_id=args.case,profile=args.profile,nproc=88,gui='on',plots=6,total_iterations=3000,minimum=settings['min_iterations'],journal_checked=True)))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
