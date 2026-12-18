"""Standalone standard-library Nastran worker, uploaded only to the Ch5 root."""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import signal
import time
from pathlib import Path

REMOTE_ROOT = Path('/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE')
SCRATCH_ROOT = Path('/tmp/panx_ch5_rt_scratch')


def checked_path(root, relative):
    path = (root / relative).resolve()
    if path == root or root not in path.parents:
        raise ValueError('Case path escapes the independent Chapter 5 root.')
    return path


def native_status(directory, stem, required):
    f06, log = directory/(stem+'.f06'), directory/(stem+'.log')
    if not f06.is_file() or not log.is_file():
        return False
    text = f06.read_text(errors='replace')
    log_text = log.read_text(errors='replace')
    return ('END OF JOB' in text and 'USER FATAL MESSAGE' not in text and 'SYSTEM FATAL MESSAGE' not in text
            and bool(re.search(r'Analysis\s+complete\s+0\b', log_text))
            and all((directory/name).is_file() and (directory/name).stat().st_size > 0 for name in required))


def run_one(job, settings):
    import fcntl
    directory = checked_path(REMOTE_ROOT, job['relative_case'])
    scratch = checked_path(SCRATCH_ROOT, job['relative_case'])
    directory.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    deck = job['deck']
    if Path(deck).name != deck or not deck.endswith('.bdf'):
        raise ValueError('A single BDF basename is required.')
    stem = Path(deck).stem
    required = job.get('required', [stem+'.op2'])
    state_file = directory/'solver_state.json'
    started = time.time()
    state = dict(status='QUEUED', relative_case=job['relative_case'], deck=deck,
                 started_epoch=started, smp=settings['smp'], pid=os.getpid())
    state_file.write_text(json.dumps(state, indent=2)+'\n')
    while True:
        with (REMOTE_ROOT/'resource.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            active = []
            for path in REMOTE_ROOT.rglob('solver_state.json'):
                try:
                    record = json.loads(path.read_text())
                except (OSError,ValueError):
                    continue
                if record.get('status')=='RUNNING':
                    active.append(record)
            tokens=sum(s['smp'] for s in active if s['smp']>1)+(settings['smp'] if settings['smp']>1 else 0)
            if sum(s['smp'] for s in active)+settings['smp'] <= 72 and len(active)<32 and tokens<=settings.get('max_parallel_tokens',32):
                state['status'] = 'RUNNING'
                state['started_epoch'] = time.time()
                state_file.write_text(json.dumps(state,indent=2)+'\n')
                break
        time.sleep(5)
    command = [settings['nastran_bin'],deck,'batch=no','scr=yes',f'sdir={scratch}',
               f"smp={settings['smp']}",f"memory={settings['memory']}"]
    with (directory/'launcher.log').open('w') as stream:
        try:
            process = subprocess.Popen(command,cwd=str(directory),stdout=stream,stderr=subprocess.STDOUT,
                                       start_new_session=True)
            code=process.wait(timeout=settings['timeout_seconds'])
            passed = code == 0 and native_status(directory,stem,required)
            state.update(status='PASS' if passed else 'FAIL', returncode=code)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
            state.update(status='TIMEOUT',returncode=None)
        except OSError as error:
            state.update(status='FAIL',reason=str(error),returncode=None)
    state.update(elapsed_s=time.time()-state['started_epoch'],queued_s=state['started_epoch']-started,finished_epoch=time.time())
    state_file.write_text(json.dumps(state,indent=2)+'\n')
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    args = parser.parse_args()
    manifest = Path(args.manifest).resolve()
    if REMOTE_ROOT not in manifest.parents:
        raise ValueError('Manifest must remain below Chapter 5 remote root.')
    data = json.loads(manifest.read_text())
    settings = data['settings']
    workers = settings['workers']
    if (workers < 1 or settings['smp'] < 1 or workers*settings['smp'] > 72 or workers > 32 or
            (settings['smp']>1 and workers*settings['smp']>settings.get('max_parallel_tokens',32))):
        raise ValueError('Remote CPU/license budget exceeded.')
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one,job,settings) for job in data['tasks']]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            manifest.with_suffix('.status.json').write_text(json.dumps(results,indent=2)+'\n')
    return 0 if all(s['status']=='PASS' for s in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
