"""固定节点独立队列，首轮完成后对未收敛/发散工况关闭FMG重算一次。"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import sys
import time
from watch_and_launch_fluent import exclusive_lock,write_state,launch_one,cpu_ticks,utilization

ROOT=Path(__file__).resolve().parent


def process_alive(record):
    try:
        fields=Path('/proc/%d/stat'%record['pid']).read_text().rsplit(') ',1)[1].split()
        return fields[0]!='Z' and fields[19]==str(record['start_ticks'])
    except FileNotFoundError:
        return False


def native_running():
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:
                if (str((proc/'cwd').resolve()).startswith(str(ROOT)+os.sep) and
                        b'fluent' in (proc/'comm').read_bytes()):
                    return True
            except OSError:
                pass
    return False


def queue_handoff(node,removed,previous):
    """锁住旧进程缓存中的迁出项，等其自然结束后按当前清单接续。"""
    import run_fluent_batch as batch
    folder=ROOT/'results_analysis';folder.mkdir(exist_ok=True)
    path=folder/('handoff_'+node+'.json')
    locks=folder/'fluent_case_locks';locks.mkdir(exist_ok=True)
    all_cases=batch.read_json(ROOT/batch.MANIFEST)['cases']
    by_id={c['case_id']:c for c in all_cases}
    with ExitStack() as stack:
        for cid in removed:
            if cid not in by_id or not stack.enter_context(exclusive_lock(locks/(cid+'.lock'))):
                raise ValueError('迁出项不存在或已被占用：'+cid)
            if batch.case_directory(by_id[cid]).exists():
                raise ValueError('迁出项已有运行目录：'+cid)
        state=dict(status='LOCKED',node=node,pid=os.getpid(),removed_case_ids=removed,previous=previous)
        write_state(path,state)
        while any(process_alive(p) for p in previous):
            time.sleep(5)
        split=json.loads((ROOT/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][node]
        assigned={cid for w in split['workers'] for cid in w['case_ids']}
        if assigned.intersection(removed):
            raise ValueError('迁出清单尚未提交，保留现场')
        # 旧worker结束前始终持锁，覆盖其首轮、FMG重试与汇总全过程。
        while native_running():
            state.update(status='WAITING_NATIVE');write_state(path,state)
            time.sleep(5)
    workers=[launch_one(node,split,w) for w in split['workers']]
    watchdog=folder/('watchdog_'+node+'.json')
    value=json.loads(watchdog.read_text(encoding='utf-8'))
    value.update(status='LAUNCHED',workers=workers,queue_handoff=True)
    write_state(watchdog,value)
    state.update(status='RELAUNCHED',workers=workers);write_state(path,state)


def retry_candidate(result):
    if result.get('settings',{}).get('fmg')=='off':return False
    return (result.get('status') in ('ITERATION_LIMIT_SAVED','SAVED_MONITOR_INVALID') or
            result.get('status')=='FAILED' and bool(re.search(
                r'floating point exception|divergence|迭代|监控窗口',result.get('message',''),re.I)))


def wait_for_core_change(node):
    path=ROOT/'results_analysis'/('.core_resize_'+node+'.lock')
    if sys.platform.startswith('linux') and path.exists():
        import fcntl
        with path.open('a') as stream:
            fcntl.flock(stream,fcntl.LOCK_SH)


def core_handoff(node,previous):
    """锁住后续派发，当前Fluent自然结束后按最新核数接续。"""
    import run_fluent_batch as batch
    folder=ROOT/'results_analysis';locks=folder/'fluent_case_locks';locks.mkdir(exist_ok=True)
    path=folder/('core_resize_'+node+'.json')
    with exclusive_lock(folder/('.core_resize_'+node+'.lock')) as acquired:
        if not acquired:return
        with ExitStack() as claims:
            split=json.loads((ROOT/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][node]
            ids=[cid for w in split['workers'] for cid in w['case_ids']]
            held=[cid for cid in ids if claims.enter_context(exclusive_lock(locks/(cid+'.lock')))]
            state=dict(status='DRAINING',node=node,pid=os.getpid(),previous=previous,
                       gated_cases=len(held),inflight_case_ids=sorted(set(ids)-set(held)))
            write_state(path,state)
            while any(process_alive(p) for p in previous) or native_running():
                time.sleep(2)
            split=json.loads((ROOT/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][node]
            need=sum(w['nproc'] for w in split['workers'])
            while True:
                before=cpu_ticks();time.sleep(2);busy=utilization(before,cpu_ticks())/100.*int(os.cpu_count() or 1)
                if busy+need<=int(os.cpu_count() or 1):break
                state.update(status='WAITING_CAPACITY',other_busy_cores=busy);write_state(path,state)
                time.sleep(10)
            legacy_path=folder/('handoff_'+node+'.json')
            legacy=json.loads(legacy_path.read_text(encoding='utf-8')) if legacy_path.exists() else {}
            old_pids={p['pid'] for p in previous}
            legacy_pid=legacy.get('pid',0)
            proc=Path('/proc/%d/cmdline'%legacy_pid)
            delegated=(legacy.get('status') in ('LOCKED','WAITING_NATIVE') and proc.exists() and b'queue_handoff' in proc.read_bytes())
            delegated=delegated or any(w['pid'] not in old_pids and Path('/proc/%d'%w['pid']).exists() for w in legacy.get('workers',[]))
            state.update(status='READY',other_busy_cores=busy,delegated=bool(delegated));write_state(path,state)
    # 新worker先等上述共享门锁，兼容原3389迁出接续进程同时自然唤醒。
    workers=legacy.get('workers',[]) if delegated else [launch_one(node,split,w) for w in split['workers']]
    if not delegated:
        watchdog=folder/('watchdog_'+node+'.json')
        value=json.loads(watchdog.read_text(encoding='utf-8'))
        value.update(status='LAUNCHED',workers=workers,core_resize=True)
        write_state(watchdog,value)
    state.update(status='HANDOFF_DELEGATED' if delegated else 'RELAUNCHED',workers=workers)
    write_state(path,state)


def main(argv=None):
    import run_fluent_batch as batch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node',required=True,choices=('3389','6001','6002'))
    p.add_argument('--worker',required=True,type=int)
    a=p.parse_args(argv)
    wait_for_core_change(a.node)
    split=json.loads((ROOT/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][a.node]
    workers={w['worker']:w for w in split['workers']}
    if a.worker not in workers:p.error('节点无此worker')
    queue=workers[a.worker]['case_ids']
    all_cases=batch.read_json(ROOT/batch.MANIFEST)['cases']
    cases=[c for c in all_cases if c['case_id'] in queue]
    if len(cases)!=len(queue):raise ValueError('worker队列不完整')
    folder=ROOT/'results_analysis';folder.mkdir(exist_ok=True)
    state_path=folder/('worker_%s_%d.json'%(a.node,a.worker))
    with exclusive_lock(folder/('.worker_%s_%d.lock'%(a.node,a.worker))) as acquired:
        if not acquired:return 0
        state=dict(status='RUNNING',node=a.node,worker=a.worker,cases=len(cases))
        write_state(state_path,state)
        fresh={c['case_id'] for c in cases if batch.collect(c)['status'] not in batch.SAVED}
        def run_cases(selected,extra):
            for case in selected:
                latest=json.loads((ROOT/'node_split_manifest.json').read_text(encoding='utf-8'))['nodes'][a.node]
                nproc=int(next(w for w in latest['workers'] if w['worker']==a.worker)['nproc'])
                state.update(active_case_id=case['case_id'],nproc=nproc)
                write_state(state_path,state)
                flags=['--all-mach','-n',str(nproc),'--gui','off','--iterations','3000','--min-iterations','800',
                       '--window','200','--tol','1e-4','--check-every','50','--tui-version','24.1','--cluster-worker']
                if batch.main(flags+extra+['--case',case['case_id']])==130:return 130
            return 0
        # 首轮允许归档并重试先前被动/主动中断且无已保存流场的算例。
        rc=run_cases(cases,['--retry-failed'])
        if rc==130:
            state.update(status='INTERRUPTED');write_state(state_path,state)
            return 130
        retry=[c['case_id'] for c in cases if c['case_id'] in fresh and retry_candidate(batch.collect(c))]
        if retry:
            state.update(status='RETRY_FMG_OFF',retry_cases=retry);write_state(state_path,state)
            rc=run_cases([c for c in cases if c['case_id'] in retry],['--fmg','off','--rerun'])
            if rc==130:
                state.update(status='INTERRUPTED',retry_cases=retry);write_state(state_path,state)
                return 130
        remaining=[dict(case_id=c['case_id'],status=batch.collect(c)['status']) for c in cases
                   if batch.collect(c)['status'] not in batch.SAVED]
        state.update(status='FINISHED',active_case_id=None,remaining=remaining,retry_cases=retry)
        write_state(state_path,state)
        batch.export_results(all_cases,set(queue),0.)
        return int(bool(remaining))


if __name__=='__main__':
    raise SystemExit(main())
