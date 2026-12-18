"""Explicitly authorized Chapter 5 remote upload, submit and result collection."""
from __future__ import annotations

import os
import posixpath
import shlex
import json
import re
from pathlib import Path, PurePosixPath

from Nastran.ch5_rt_ase.config import require, output_path


def password_from_environment(config):
    value = os.environ.get(config['remote']['password_environment'])
    if not value:
        raise RuntimeError('Set MA37B_SSH_PASSWORD in the process environment.')
    return value


def resource_plan(config, jobs, smp=None):
    remote = config['remote']
    smp = remote['smp_per_job'] if smp is None else smp
    require(isinstance(smp, int) and 1 <= smp <= remote['max_total_threads'], 'Invalid SMP count.')
    require(isinstance(jobs, int) and jobs >= 0, 'Jobs must be a nonnegative integer.')
    workers = min(jobs, remote['max_workers'], remote['max_licenses'], remote['max_total_threads'] // smp)
    if smp>1:
        workers=min(workers,remote.get('max_parallel_tokens',32)//smp)
    require(not jobs or workers>0,'SMP exceeds the available Parallel token budget.')
    return dict(workers=workers, smp_per_job=smp, total_threads=workers*smp)


def prepared_command(config, relative_case, deck='main_sol145.bdf', smp=None):
    require(relative_case and not relative_case.startswith('/') and
            '..' not in relative_case.split('/'), 'Case must stay beneath the Chapter 5 remote root.')
    require('/' not in deck and '\\' not in deck and deck.endswith('.bdf'), 'Use one BDF basename.')
    remote = config['remote']
    plan = resource_plan(config, 1, smp)
    path = posixpath.join(remote['remote_root'], relative_case)
    scratch = posixpath.join(remote['remote_scratch_root'], relative_case)
    quote = shlex.quote
    command = f"cd {quote(path)} && {quote(remote['nastran_bin'])} {quote(deck)} "
    command += f"smp={plan['smp_per_job']} memory={quote(remote['memory_per_job'])} "
    command += f"scr=yes sdir={quote(scratch)} batch=no"
    return dict(command=command, execution_enabled=bool(config['solver_enabled']), resources=plan)


class RemoteClient:
    def __init__(self, config, *, run=False):
        require(run and config['solver_enabled'], 'Remote access requires solver_enabled and explicit --run.')
        import paramiko
        self.config = config
        self.remote = config['remote']
        require(self.remote['remote_root'] == '/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE', 'Unexpected remote root.')
        require(self.remote['remote_scratch_root'] == '/tmp/panx_ch5_rt_scratch', 'Unexpected remote scratch root.')
        self.client = paramiko.SSHClient()
        self.client.load_system_host_keys()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.client.connect(self.remote['host'],port=self.remote['port'],username=self.remote['username'],
                            password=password_from_environment(config),look_for_keys=False,allow_agent=False,timeout=30)
        self.sftp = self.client.open_sftp()

    def remote_path(self, relative):
        path = PurePosixPath(relative)
        require(not path.is_absolute() and '..' not in path.parts and str(path) != '.', 'Invalid remote relative path.')
        return posixpath.join(self.remote['remote_root'],str(path))

    def mkdir(self, relative):
        target = self.remote_path(relative)
        self.command('mkdir -p '+shlex.quote(target))

    def command(self, command):
        _, stdout, stderr = self.client.exec_command(command,timeout=60)
        out, err = stdout.read().decode('utf-8','replace'), stderr.read().decode('utf-8','replace')
        code = stdout.channel.recv_exit_status()
        require(code == 0, f'Remote command failed ({code}): {err[-1000:]}')
        return out

    def upload(self, local, relative):
        local = Path(local).resolve()
        require(local.is_file(), 'Missing local input file.')
        target = self.remote_path(relative)
        self.command('mkdir -p '+shlex.quote(posixpath.dirname(target)))
        self.sftp.put(str(local),target+'.upload')
        self.sftp.posix_rename(target+'.upload',target)

    def download(self, relative, local):
        local = output_path(local)
        local.parent.mkdir(parents=True,exist_ok=True)
        temporary = local.with_name(local.name+'.download')
        self.sftp.get(self.remote_path(relative),str(temporary))
        temporary.replace(local)

    def read_json(self, relative):
        with self.sftp.open(self.remote_path(relative),'r') as stream:
            return json.loads(stream.read().decode())

    def close(self):
        self.sftp.close()
        self.client.close()


def submit(config, tasks=None, batch='modal_native', *, run=False, smp=None):
    if not run or not config['solver_enabled']:
        raise RuntimeError('Submission requires explicit --run and solver_enabled=true.')
    require(bool(tasks), 'At least one prepared task is required.')
    plan = resource_plan(config,len(tasks),smp)
    client = RemoteClient(config,run=run)
    try:
        for task in tasks:
            try:
                previous=client.read_json(task['relative_case']+'/solver_state.json')
            except FileNotFoundError:
                previous={}
            require(previous.get('status') not in ('QUEUED','RUNNING'),'Case already active: '+task['relative_case'])
            case_dir = client.remote_path(task['relative_case'])
            deck_path = case_dir+'/'+task['deck']
            with client.sftp.open(deck_path,'r') as stream:
                deck_text = stream.read().decode('ascii')
            includes = re.findall(r"INCLUDE\s+'([^']+)'",deck_text,re.I)
            for filename in [task['deck'],*includes]:
                path = posixpath.normpath(posixpath.join(case_dir,filename))
                require(path.startswith(config['remote']['remote_root']+'/'),'INCLUDE escaped Chapter 5 root.')
                require(client.sftp.stat(path).st_size>0,'Remote input upload is incomplete: '+filename)
        relative = f'batches/{batch}.json'
        client.remote_path(relative)
        manifest = dict(tasks=tasks,settings=dict(workers=plan['workers'],smp=plan['smp_per_job'],
            memory=config['remote']['memory_per_job'],nastran_bin=config['remote']['nastran_bin'],
            max_parallel_tokens=config['remote'].get('max_parallel_tokens',32),
            timeout_seconds=config['remote']['timeout_seconds']))
        directory = output_path(Path(config['m2_output_dir'])/'results_analysis')
        directory.mkdir(parents=True,exist_ok=True)
        path = directory/(batch+'_manifest.json')
        path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        client.upload(Path(__file__).with_name('remote_worker.py'),'remote_worker.py')
        client.upload(path,relative)
        root = config['remote']['remote_root']
        python = config['remote'].get('python_bin','/opt/anaconda3/bin/python')
        command = ('nohup '+shlex.quote(python)+' -B '+shlex.quote(root+'/remote_worker.py')+
                   ' --manifest '+shlex.quote(client.remote_path(relative))+' > '+
                   shlex.quote(root+'/batches/'+batch+'.log')+' 2>&1 < /dev/null & echo $!')
        pid = int(client.command(command).strip())
        return dict(pid=pid,manifest=relative,resources=plan,status='SUBMITTED')
    finally:
        client.close()
