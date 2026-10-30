"""Dedicated scratch preflight and native allocation checks for the Ma4 recovery."""

import re
import shutil
import tempfile
from pathlib import Path

from Nastran.current_flutter import require


MIN_FREE_BYTES = 50*1024**3


def scratch_directory(config):
    values = [a.split('=', 1)[1].strip('"\'') for a in config.nastran_command_args
        if a.split('=', 1)[0].lower() in ('sdir', 'sdirectory')]
    require(len(values) <= 1, 'Only one scratch directory argument is allowed.')
    if not values or values[0] == '.':
        return None
    value = Path(values[0])
    require(value.is_absolute() and value.parent != value and not str(value).startswith('\\\\'),
        'Recovery scratch must be an absolute local dedicated directory.')
    return value


def preflight(directory):
    directory = Path(directory)
    require(not any(p.is_symlink() or p.is_junction() for p in (directory, *directory.parents)),
        'Recovery scratch may not traverse a symbolic link or junction.')
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    require(free >= MIN_FREE_BYTES, 'Recovery scratch requires at least 50 GiB free.')
    probe = renamed = None
    try:
        with tempfile.NamedTemporaryFile(prefix='ma4_probe_', suffix='.tmp', dir=directory, delete=False) as stream:
            probe = Path(stream.name)
            stream.write(b'MA4 SCRATCH PROBE\n')
        require(probe.read_bytes() == b'MA4 SCRATCH PROBE\n', 'Scratch probe readback failed.')
        destination = probe.with_suffix('.renamed')
        probe.rename(destination)
        renamed = destination
        renamed.unlink()
    finally:
        for item in (probe, renamed):
            if item is not None:
                item.unlink(missing_ok=True)
    return dict(status='PASS', directory=str(directory.resolve()), free_bytes=free,
        minimum_free_bytes=MIN_FREE_BYTES, probe='CREATE_WRITE_READ_RENAME_DELETE_PASS')


def check_allocations(directory, expected, *, buffered_raw=False):
    directory, expected = Path(directory), Path(expected).resolve()
    log = (directory/'main_sol145.log').read_text(errors='replace')
    f04 = (directory/'main_sol145.f04').read_text(errors='replace')
    require(re.search(r'(?im)^\s*sysfield=mapio=no,report=yes,timing=yes(?:\s|$)', log),
        'Native log does not confirm mapio=no, report=yes and timing=yes.')
    assigned = dict(re.findall(r"(?im)^\s*(SDIR|DBS)='([^']+)'", log))
    require(set(assigned) == {'SDIR', 'DBS'}, 'Native SDIR/DBS assignments are missing.')
    for name, value in assigned.items():
        actual = Path(value)
        if not actual.is_absolute():
            actual = directory/actual
        require(actual.resolve().is_relative_to(expected), 'Native '+name+' is outside dedicated scratch.')
    physical = {}
    for key in ('MASTER', 'DBALL', 'SCRATCH', 'SCR300'):
        matches = re.findall(r'(?im)^\s*(\S+\.'+key+r')\s+.*$', f04)
        valid = [v for v in matches if Path(v).is_absolute() and Path(v).resolve().is_relative_to(expected)]
        require(valid, 'F04 does not confirm dedicated '+key+' allocation.')
        physical[key] = valid[0]
    flags = {}
    if buffered_raw:
        for key in ('SCRATCH', 'SCR300'):
            matches = re.findall(r'(?im)^\s*\S+\.'+key+r'\s+\d+\s+R/W\s+([ABMR ]+?)\s+(?:\d+(?:KB|MB|GB)|N/A)', f04)
            matches = [v.replace(' ', '') for v in matches]
            require(any('B' in v and 'R' in v and 'M' not in v for v in matches),
                'F04 does not confirm buffered RAW block I/O for '+key)
            flags[key] = matches[-1]
    return dict(status='PASS', expected_directory=str(expected), log_assignments=assigned,
        physical_files=physical, mapio='NO', buffered_raw=buffered_raw, physical_flags=flags)


def failure_details(directory):
    path = Path(directory)/'main_sol145.f06'
    if not path.is_file():
        return None
    tail = path.read_text(encoding='gb18030', errors='replace')[-5000:]
    match = re.search(r'USER FATAL MESSAGE 1250 \(BIOERS\).*?STATUS\s*=\s*(\d+).*?LOGNAME\s*=\s*(\w+).*?FILE\s*=\s*([^\r\n]+)', tail, re.S)
    if match:
        return dict(native_message=1250, module='BIOERS', status=int(match[1]),
            logical_file=match[2], file=match[3].strip(), after_end_of_job=0 <= tail.rfind('END OF JOB') < match.start())
    return None
