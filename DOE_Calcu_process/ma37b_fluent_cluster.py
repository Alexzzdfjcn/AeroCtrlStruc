#!/usr/bin/env python3
"""共享目录下按工况数分配节点，以SSH并行启动Fluent，完成后统一提取。"""
import importlib.util
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / 'run_fluent_batch.py'
if not RUNNER.is_file():  # 项目内源码与交付包共用同一实现。
    RUNNER = ROOT / 'ma37b_fluent_multimach.py'
spec = importlib.util.spec_from_file_location('ma37b_cluster_batch', RUNNER)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)

VALUE_OPTIONS = ('fmg', 'nproc','gui','plot_coefficients','plot_every','monitor_coefficients','monitor_every',
                 'iterations','min_iterations','window','tol','check_every','idle_timeout','tui_version')


def build_parser():
    parser = batch.build_parser()
    parser.description = __doc__
    parser.set_defaults(gui='off')
    parser.add_argument('--nodes', nargs='+', help='选择节点，按原样使用：--nodes node01 node02；也支持逗号分隔')
    parser.add_argument('--launch', choices=('ssh','manual'), default='ssh', help='ssh并行启动（默认）；manual只输出各节点独立终端命令')
    parser.add_argument('--output', choices=('summary','stream'), default='summary', help='总终端输出：summary仅工况结果（默认），stream实时交错全部输出；两者均分节点保存完整日志')
    parser.add_argument('--dry-run', action='store_true', help='仅检查输入、显示分配及命令，不连接节点、不求解或提取')
    parser.add_argument('--worker-node', help='手动终端内部参数：只执行本节点在共同--nodes列表中的份额，结束不提取')
    parser.add_argument('--remote-dir', help='节点上的共享目录绝对路径，默认本脚本目录')
    parser.add_argument('--remote-python', default=sys.executable, help='节点Python可执行文件，默认本次控制器Python绝对路径；可显式覆盖，不附带额外参数')
    parser.add_argument('--fluent-bin', help='Fluent可执行文件；显式设置时传给各节点FLUENT_BIN，否则使用节点自身环境')
    return parser


def selected_cases(args):
    source = json.loads((ROOT / batch.MANIFEST).read_text(encoding='utf-8'))
    cases = source['cases']
    if source.get('mesh_unit')!='mm' or source.get('coefficient_frame')!='FRD':
        raise ValueError('清单必须为mm网格和FRD系数')
    if (not cases or len({c['case_id'] for c in cases})!=len(cases)
            or [c['index'] for c in cases]!=list(range(1,len(cases)+1))):
        raise ValueError('工况清单为空、ID重复或序号不连续')
    available = {c['mach'] for c in cases}
    wanted = set(args.mach or available)
    if wanted - available:
        raise ValueError(f'未知Ma：{sorted(wanted-available)}；可选{sorted(available)}')
    filtered = [c for c in cases if c['mach'] in wanted]
    ids = {c['case_id'] for c in filtered}
    if set(args.case or []) - ids:
        raise ValueError('指定的--case不属于所选Ma或清单')
    first,last = args.start if args.start is not None else 1,args.end if args.end is not None else len(cases)
    if not 1<=first<=last<=len(cases):
        raise ValueError(f'序号需满足1 <= start <= end <= {len(cases)}')
    filtered = [c for c in filtered if first<=c['index']<=last and (not args.case or c['case_id'] in args.case)]
    if not filtered:
        raise ValueError('所选Ma、工况ID与序号范围没有共同工况')
    for c in filtered:
        expected=f"MA37B_Fluent_{c['geometry_id']}_Ma{batch.mach_tag(c['mach'])}_{c['state']}"
        if c['case_id']!=expected:raise ValueError('工况ID、Ma与几何/状态不一致')
        batch.mesh_path(c)
        batch.flow_type(c)
    return filtered, sorted(wanted)


def node_names(values):
    nodes = [n for value in (values or []) for n in value.split(',')]
    if len(nodes)!=len(set(nodes)) or any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*',n) for n in nodes):
        raise ValueError('节点名称重复或无效；例如node01 node02，或node1,node2；不自动转换主机别名')
    return nodes


def allocation(cases, nodes):
    return {node:cases[i::len(nodes)] for i,node in enumerate(nodes)}


def runner_options(args):
    options=[]
    for key in VALUE_OPTIONS:
        options += ['--'+key.replace('_','-'),str(getattr(args,key))]
    for key in ('retry_failed','rerun'):
        if getattr(args,key):options += ['--'+key.replace('_','-')]
    return options


def selector_options(args):
    options=['--mach',*map(str,args.mach)] if args.mach else ['--all-mach']
    for cid in args.case or []:options += ['--case',cid]
    for key in ('start','end'):
        if getattr(args,key) is not None:options += ['--'+key,str(getattr(args,key))]
    return options


def worker_shell(args, node, nodes):
    remote_root=args.remote_dir or str(ROOT)
    values=[args.remote_python,'-B','-X','utf8','./run_fluent_cluster.py',
            '--nodes',*nodes,'--worker-node',node,*selector_options(args),*runner_options(args)]
    if args.fluent_bin:values += ['--fluent-bin',args.fluent_bin]
    return 'cd -- '+shlex.quote(remote_root)+' && exec '+shlex.join(values)


def remote_command(args, node, nodes):
    return shlex.join(['bash','-lc',worker_shell(args,node,nodes)])


def ssh_command(args, node, nodes, automatic=True):
    options=['ssh','-X' if args.gui=='on' else '-x']
    if automatic:options += ['-o','BatchMode=yes','-o','ConnectTimeout=15']
    return [*options,node,remote_command(args,node,nodes)]


def check_inputs(cases, args):
    settings={key:getattr(args,key) for key in ('iterations','min_iterations','window','tol','check_every','tui_version')}
    template=(ROOT / batch.TEMPLATE).read_text(encoding='utf-8')
    for case in cases:
        mesh=batch.mesh_path(case)
        if not mesh.is_file():raise FileNotFoundError(mesh)
        batch.make_journal(case,settings,template,args.gui,args.plot_coefficients,args.plot_every)


def run_worker(args, node, assigned):
    if not assigned:
        print(f'[节点 {node}] 没有分配工况。',flush=True)
        return 0
    command=[sys.executable,'-B','-X','utf8',str(RUNNER),*runner_options(args),'--cluster-worker']
    for case in assigned:command += ['--case',case['case_id']]
    print(f'[节点 {node}] Python={sys.executable}；本节点串行{len(assigned)}工况，每工况{args.nproc}核；结束不写公共汇总。',flush=True)
    env=None
    if args.fluent_bin:
        import os
        env=dict(os.environ,FLUENT_BIN=args.fluent_bin)
    return subprocess.call(command,cwd=ROOT,env=env)


def extract(args, machs, *, recover=False):
    command=[sys.executable,'-B','-X','utf8',str(RUNNER),'--mach',*map(str,machs),
             '--recover-checkpoint' if recover else '--extract-only']
    if recover:
        for case in args.case or []:command += ['--case',case]
        for key in ('start','end'):
            if getattr(args,key) is not None:command += ['--'+key,str(getattr(args,key))]
    return subprocess.call(command,cwd=ROOT)


def launch(args, nodes, plan, machs):
    if not sys.platform.startswith('linux'):
        raise ValueError('实际SSH分配需要在Linux服务器运行；本机可用--dry-run/--check/--launch manual')
    import fcntl
    analysis=ROOT/'results_analysis'
    analysis.mkdir(exist_ok=True)
    scope='Ma'+'_'.join(batch.mach_tag(m) for m in machs)+'_'+'_'.join(n.replace('@','_') for n in nodes)
    # 相同Ma和节点列表的总入口不能同时提交，独立Ma/节点列表可并行。
    with (analysis/('cluster_'+scope+'.lock')).open('a') as claim:
        try:fcntl.flock(claim.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('相同Ma和节点列表的集群入口正在运行，请勿重复提交')
        processes=[]
        threads=[]
        codes={}
        started=time.monotonic()
        log_folder=analysis/'cluster_logs'/scope
        log_folder.mkdir(parents=True,exist_ok=True)
        log_paths={node:log_folder/(node+'.log') for node in nodes if plan[node]}
        display_lock=threading.Lock()
        log_errors={}
        def output(node,process):
            try:
                with log_paths[node].open('a',encoding='utf-8') as report:
                    report.write('\n[集群会话] '+time.strftime('%Y-%m-%d %H:%M:%S')+'\n')
                    report.flush()
                    for line in process.stdout:
                        report.write(line);report.flush()
                        finished=re.search(r'\b(?:MONITOR_CONVERGED|ITERATION_LIMIT_SAVED|FAILED|INTERRUPTED|SAVED_[A-Z_]+)\b.*用时',line)
                        show=(args.output=='stream' or finished or '复用已保存结果' in line or '跳过已有目录' in line or line.startswith('[错误]'))
                        if show:
                            text=line.rstrip() if args.output=='stream' else line.split('；日志',1)[0].rstrip()
                            with display_lock:print(f'[{node}] {text}',flush=True)
            except OSError as exc:
                log_errors[node]=str(exc)
                with display_lock:print(f'[日志错误] {node}: {exc}',file=sys.stderr,flush=True)
        try:
            for node in nodes:
                if not plan[node]:continue
                p=subprocess.Popen(ssh_command(args,node,nodes),stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
                processes.append((node,p))
                print(f'[启动] {node}：{len(plan[node])}工况；完整日志 {log_paths[node]}',flush=True)
                thread=threading.Thread(target=output,args=(node,p),daemon=True)
                threads.append(thread);thread.start()
            for node,p in processes:codes[node]=p.wait()
            for thread in threads:thread.join()
        except KeyboardInterrupt:
            for _,p in processes:
                if p.poll() is None:p.terminate()
            print('[中断] 已断开本入口SSH；远端任务可能仍在运行，请在对应节点检查。',file=sys.stderr)
            return 130
        except OSError:
            for _,p in processes:
                if p.poll() is None:p.terminate()
            raise
        print(f'[节点结束] {codes}',flush=True)
        # 仅由总入口提取一次；其它终端仍在计算时全局锁会拒绝，保留原汇总。
        extraction=extract(args,machs)
        state='COMPLETED' if not any(codes.values()) and not log_errors and extraction==0 else 'WORKER_OR_EXTRACTION_FAILED'
        summary=dict(status=state,selected_machs=machs,nodes=nodes,case_count=sum(map(len,plan.values())),
            cases_by_node={n:len(v) for n,v in plan.items()},nproc_per_case=args.nproc,
            node_exit_codes=codes,extraction_exit_code=extraction,output_mode=args.output,
            node_logs={n:str(p.relative_to(ROOT)) for n,p in log_paths.items()},log_errors=log_errors,
            elapsed_seconds=round(time.monotonic()-started,2))
        batch.write_json(analysis/('cluster_'+scope+'_summary.json'),summary)
        if extraction:
            print('[提取未完成] 如其它终端仍持有计算锁，待结束后执行本入口 --extract-only。',file=sys.stderr)
        return int(any(codes.values()) or bool(log_errors) or extraction!=0)


def main(argv=None):
    parser=build_parser()
    args=parser.parse_args(argv)
    if args.cluster_worker:parser.error('--cluster-worker由底层脚本使用；手动份额用--worker-node')
    batch.validate_options(args,parser)
    nodes=node_names(args.nodes)
    if args.remote_dir and not args.remote_dir.startswith('/'):
        parser.error('--remote-dir须为Linux绝对路径')
    if not args.remote_python.strip():parser.error('--remote-python不能为空')
    if args.worker_node and (args.worker_node not in nodes or args.check or args.extract_only or args.recover_checkpoint or args.dry_run or args.launch=='manual'):
        parser.error('--worker-node需属于--nodes，且不能与预览、检查、提取或恢复组合')
    cases,machs=selected_cases(args)
    if args.extract_only or args.recover_checkpoint:
        if args.dry_run or args.launch=='manual':parser.error('仅提取/恢复不与预览或manual组合')
        return extract(args,machs,recover=args.recover_checkpoint)
    check_inputs(cases,args)
    if not nodes:
        if args.check:
            print(f'[检查] {len(cases)}工况输入通过；未连接节点。');return 0
        parser.error('计算或分配需指定--nodes，例如--nodes node01 node02')
    plan=allocation(cases,nodes)
    if args.worker_node:return run_worker(args,args.worker_node,plan[args.worker_node])
    print(f'[分配] Ma={machs}，{len(cases)}工况，{len(nodes)}节点，每工况{args.nproc}核；按清单顺序轮流分配。',flush=True)
    for node,assigned in plan.items():print(f'  {node}: {len(assigned)}工况',flush=True)
    if args.check:
        print('[检查] 路径与journal参数通过；未连接节点、未检查远端环境。');return 0
    if args.dry_run or args.launch=='manual':
        print('[预览] 以下命令可分别粘贴到不同终端执行；所有终端保持相同--nodes顺序和工况筛选。')
        for node in nodes:
            if plan[node]:
                print(f'\n# 终端 {node}，先登录：')
                print(shlex.join(['ssh','-X' if args.gui=='on' else '-x',node]))
                print('# 登录后执行：')
                print(worker_shell(args,node,nodes))
        print('[汇总] 各节点结束后执行：bash ./run_fluent_cluster.sh --mach '+' '.join(map(str,machs))+' --extract-only')
        return 0
    if not shutil.which('ssh'):raise ValueError('找不到ssh')
    return launch(args,nodes,plan,machs)


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f'[错误] 集群入口停止：{exc}',file=sys.stderr,flush=True)
        sys.exit(1)
