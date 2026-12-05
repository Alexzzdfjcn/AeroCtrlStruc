"""按批次串行计算，全部首轮结束后关闭FMG重算未收敛算例一次。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent


def retry_candidate(result):
    if result.get('settings', {}).get('fmg') == 'off':
        return False
    if result.get('status') in {'ITERATION_LIMIT_SAVED', 'SAVED_MONITOR_INVALID'}:
        return True
    return (result.get('status') == 'FAILED' and
            bool(re.search(r'floating point exception|divergence|迭代|监控窗口',
                           result.get('message', ''), re.I)))


def main(argv=None):
    import run_fluent_batch as batch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-n', '--nproc', type=int, default=128, help='单例线程数，1至128')
    parser.add_argument('--iterations', type=int, default=3000, help='每轮单例迭代上限，至少1000')
    parser.add_argument('--tol', type=float, default=1e-4, help='六分量绝对峰峰值阈值')
    parser.add_argument('--check', action='store_true', help='仅检查全部输入，不运行Fluent')
    args = parser.parse_args(argv)
    base = ['--all-mach', '-n', str(args.nproc), '--iterations', str(args.iterations),
            '--min-iterations', '1000', '--window', '200', '--check-every', '50',
            '--tol', str(args.tol), '--gui', 'off', '--tui-version', '24.1']
    if not 1 <= args.nproc <= 128:
        parser.error('本任务单例线程数必须为1至128')
    if args.check:
        return batch.main([*base, '--check'])
    if not sys.platform.startswith('linux'):
        parser.error('实际计算需要Linux')
    import fcntl
    with (ROOT / '.validation_sequence.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases = batch.read_json(ROOT / batch.MANIFEST)['cases']
        summary_path = ROOT / 'results_analysis/analysis_summary.json'
        summary = batch.read_json(summary_path)
        sequence = summary.setdefault('sequence', {})
        sequence.update(status='RUNNING', started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        nproc=args.nproc, simultaneous_cases=1, iterations=args.iterations,
                        tol=args.tol, retry_policy='once_after_all_first_passes_fmg_off')
        def save():
            batch.write_json(summary_path, summary)
        save()
        try:
            for phase in (0, 1, 2):
                ids = [c['case_id'] for c in cases if c['batch'] == phase]
                if not ids:
                    continue
                sequence.update(current_phase=f'first_pass_batch_{phase}')
                save()
                print(f'[顺序] 首轮批次{phase}，{len(ids)}例，FMG on，单例{args.nproc}线程', flush=True)
                batch.main([*base, '--fmg', 'on', *(v for cid in ids for v in ('--case', cid))])
            retry = [c['case_id'] for c in cases if retry_candidate(batch.collect(c))]
            sequence.update(current_phase='retry_fmg_off', retry_cases=retry)
            save()
            if retry:
                print(f'[顺序] 全部首轮结束；{len(retry)}例关闭FMG重算一次', flush=True)
                batch.main([*base, '--fmg', 'off', '--rerun',
                            *(v for cid in retry for v in ('--case', cid))])
            records = [(c, batch.collect(c)) for c in cases]
            counts = dict(Counter(r['status'] for _, r in records))
            remaining = [dict(case_id=c['case_id'], status=r['status'], message=r.get('message', ''),
                              run_directory=str(batch.case_directory(c).relative_to(ROOT)))
                         for c, r in records if r['status'] != 'MONITOR_CONVERGED']
            sequence.update(status='COMPLETED' if not remaining else 'COMPLETED_WITH_LIMITATIONS',
                            current_phase='finished', counts=counts, remaining=remaining,
                            completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            summary['status'] = sequence['status']
            summary['fluent_solver'] = 'FINISHED'
            save()
            print('[结束] ' + json.dumps(counts, ensure_ascii=False), flush=True)
            return int(bool(remaining))
        except BaseException as exc:
            sequence.update(status='INTERRUPTED_OR_FAILED', message=str(exc))
            save()
            raise


if __name__ == '__main__':
    raise SystemExit(main())
