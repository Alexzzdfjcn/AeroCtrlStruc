"""Linux Python 3.8：显式 nohup、CPU/load 门控与空闲核数预留防超卖逐路启动节点 worker。"""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
DEFAULT_RESERVE={'6002':4.0,'6001':8.0,'3389':16.0}


def free_cores(cpu,load,total_cores):
    busy=max(cpu,load)/100.*float(total_cores)
    return float(total_cores)-busy


def eligible(cpu,load,threshold,*,total_cores=None,worker_nproc=64,reserve_cores=0.,require_threshold=True):
    if not (0<=cpu<=100 and 0<=load):
        return False
    if require_threshold and not (cpu<threshold and load<threshold):
        return False
    if total_cores is not None:
        return free_cores(cpu,load,total_cores)>=float(worker_nproc)+float(reserve_cores)
    return True


def cpu_ticks(path='/proc/stat'):
    values=[int(x) for x in Path(path).read_text().splitlines()[0].split()[1:]]
    # guest/guest_nice已包含于user/nice。
    return sum(values[:8]),values[3]+(values[4] if len(values)>4 else 0)


def utilization(before,after):
    total=after[0]-before[0];idle=after[1]-before[1]
    if total<=0 or not 0<=idle<=total:
        raise ValueError('无效/proc/stat采样')
    return 100.*(total-idle)/total


@contextmanager
def exclusive_lock(path):
    if sys.platform.startswith('linux'):
        import fcntl
        with Path(path).open('a') as stream:
            try:
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
    else:
        import msvcrt
        with Path(path).open('a+b') as stream:
            stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def write_state(path,value):
    temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def launch_one(node,split,worker):
    log=ROOT/'results_analysis'/('worker_%s_%d.log'%(node,worker['worker']))
    env=os.environ.copy();env['FLUENT_BIN']=split['fluent_bin']
    if split.get('license_server'):
        env['ANSYSLMD_LICENSE_FILE']=split['license_server']
    fluent_dir=str(Path(split['fluent_bin']).parent)
    env['PATH']=fluent_dir+os.pathsep+env.get('PATH','')
    env.pop('MA37B_SSH_PASSWORD',None)
    nproc=int(worker.get('nproc',64))
    with log.open('ab') as stream:
        proc=subprocess.Popen(['nohup',sys.executable,'-u',str(ROOT/'run_ma37b_rt_node_worker.py'),
              '--node',node,'--worker',str(worker['worker'])],cwd=str(ROOT),env=env,
              stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
              start_new_session=True,close_fds=True)
    return dict(worker=worker['worker'],pid=proc.pid,nproc=nproc,log=log.name,nohup=True)


def launch(node):
    split=json.loads((ROOT/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][node]
    return [launch_one(node,split,w) for w in split['workers']]


def main(argv=None):
    if hasattr(signal,'SIGHUP'):
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node',required=True,choices=('3389','6001','6002'))
    p.add_argument('--threshold',type=float,default=50.)
    p.add_argument('--interval',type=float,default=60.)
    p.add_argument('--sample-sec',type=float,default=10.)
    p.add_argument('--consecutive',type=int,default=2)
    p.add_argument('--reserve-cores',type=float,default=None)
    p.add_argument('--stagger-sec',type=float,default=90.)
    a=p.parse_args(argv)
    reserve=DEFAULT_RESERVE[a.node] if a.reserve_cores is None else a.reserve_cores
    if (not 0<a.threshold<=100 or not all(math.isfinite(v) and v>0 for v in (a.interval,a.sample_sec,a.stagger_sec))
            or not (math.isfinite(reserve) and reserve>=0) or a.consecutive<1):
        p.error('阈值(0,100]；时间为正；预留核数非负；连续次数至少1')
    folder=ROOT/'results_analysis';folder.mkdir(exist_ok=True)
    path=folder/('watchdog_'+a.node+'.json')
    split=json.loads((ROOT/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][a.node]
    total_cores=int(os.cpu_count() or 1)
    with exclusive_lock(folder/('.watchdog_'+a.node+'.lock')) as acquired:
        if not acquired:return 0
        previous=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if previous.get('status')=='LAUNCHED':return 0
        launched=list(previous.get('workers',[]))
        done_ids={w['worker'] for w in launched}
        pending=[w for w in split['workers'] if w['worker'] not in done_ids]
        streak=0
        while pending:
            next_worker=pending[0]
            need_nproc=int(next_worker.get('nproc',64))
            before=cpu_ticks();time.sleep(a.sample_sec);after=cpu_ticks()
            cpu=utilization(before,after)
            load=os.getloadavg()[0]/total_cores*100.
            est_free=free_cores(cpu,load,total_cores)
            ok=eligible(cpu,load,a.threshold,total_cores=total_cores,worker_nproc=need_nproc,
                        reserve_cores=reserve,require_threshold=(len(launched)==0))
            streak=streak+1 if ok else 0
            state=dict(status='PARTIAL_WATCHING' if launched else 'WATCHING',
                       node=a.node,watchdog_pid=os.getpid(),nohup=True,
                       total_cores=total_cores,reserve_cores=reserve,
                       next_worker=next_worker['worker'],next_worker_nproc=need_nproc,
                       required_free_cores=need_nproc+reserve,
                       cpu_percent=cpu,normalized_load_percent=load,
                       estimated_free_cores=est_free,consecutive=streak,
                       threshold=a.threshold,workers=launched,
                       sampled_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            write_state(path,state)
            if streak>=a.consecutive:
                rec=launch_one(a.node,split,next_worker)
                launched.append(rec)
                pending.pop(0)
                streak=0
                state.update(workers=launched,
                             status='LAUNCHED' if not pending else 'PARTIAL_WATCHING')
                write_state(path,state)
                if pending:
                    # 等待新启动的64核Fluent在/proc/stat和loadavg中充分体现后再判断是否启动下一路。
                    time.sleep(a.stagger_sec)
                continue
            if streak==0:
                time.sleep(max(0.,a.interval-a.sample_sec))
        return 0


if __name__=='__main__':
    raise SystemExit(main())
