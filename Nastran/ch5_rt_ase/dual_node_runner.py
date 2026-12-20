"""Dual-node (6002 + 3389) MSC Nastran dispatcher for m6_symmetric_c5_closing.

Strictly enforces:
- Node 6002: /home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE (max_parallel_tokens=32)
- Node 3389: /home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE_sym (STRICT workers*smp <= 64)
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import textwrap
from pathlib import Path, PurePosixPath
from typing import Any

from Nastran.ch5_rt_ase.config import output_path, require

NODE_SPECS: dict[str, dict[str, Any]] = {
    "6002": {
        "host": "10.181.116.53",
        "port": 6002,
        "username": "panx",
        "remote_root": "/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE",
        "remote_scratch_root": "/tmp/panx_ch5_rt_scratch",
        "nastran_bin": "/opt/MSC.Software/MSC_Nastran/2024.2/bin/nast20242",
        "env_script": None,
        "python_bin": "/opt/anaconda3/bin/python",
        "max_total_threads": 72,
        "max_parallel_tokens": 32,
        "max_workers": 32,
    },
    "3389": {
        "host": "10.181.116.53",
        "port": 3389,
        "username": "panx",
        "remote_root": "/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE_sym",
        "remote_scratch_root": "/tmp/nastran_scr_panx",
        "nastran_bin": "/opt/msc/MSC_Nastran/2024.2/bin/nast20242",
        "env_script": "/home/panx/Downloads/MSC.Nastran.2024.2.Linux64-SSQ/msc_nastran_2024_2.env",
        "python_bin": "python3",
        "max_total_threads": 64,       # User-authorized strict cap out of 256 cores
        "max_parallel_tokens": 64,
        "max_workers": 32,
    },
}


def validate_node_budget(node: str, jobs: int, smp: int, max_workers: int | None = None) -> dict[str, int]:
    """Validate and compute safe concurrent workers & thread count for a node."""
    require(node in NODE_SPECS, f"Unknown compute node: {node}")
    spec = NODE_SPECS[node]
    require(isinstance(smp, int) and 1 <= smp <= spec["max_total_threads"], f"Invalid smp={smp} for node {node}.")
    require(isinstance(jobs, int) and jobs >= 0, "jobs must be nonnegative.")
    cap_workers = spec["max_workers"] if max_workers is None else min(max_workers, spec["max_workers"])
    workers = min(jobs, cap_workers, spec["max_total_threads"] // smp)
    if smp > 1:
        workers = min(workers, spec["max_parallel_tokens"] // smp)
    if node == "3389":
        require(workers * smp <= 64, f"3389 thread cap (64) exceeded: {workers} * {smp}")
    require(not jobs or workers > 0, f"smp={smp} exceeds budget on node {node}.")
    return {"workers": int(workers), "smp": int(smp), "total_threads": int(workers * smp)}


def render_remote_worker(node: str) -> str:
    """Render a standalone stdlib worker script tailored to node 6002 or 3389."""
    spec = NODE_SPECS[node]
    env_line = (
        f"source {shlex.quote(spec['env_script'])} && "
        if spec["env_script"]
        else ""
    )
    return textwrap.dedent(
        f'''\
        """Standalone dual-node Nastran worker for node {node}."""
        import argparse
        import concurrent.futures
        import fcntl
        import json
        import os
        import re
        import shlex
        import signal
        import subprocess
        import time
        from pathlib import Path

        NODE = {node!r}
        REMOTE_ROOT = Path({spec["remote_root"]!r})
        SCRATCH_ROOT = Path({spec["remote_scratch_root"]!r})
        MAX_THREADS = {spec["max_total_threads"]}
        MAX_TOKENS = {spec["max_parallel_tokens"]}
        ENV_PREFIX = {env_line!r}


        def checked_path(root, relative):
            path = (root / relative).resolve()
            if path == root or root not in path.parents:
                raise ValueError("Case path escapes node root: " + str(relative))
            return path


        def native_status(directory, stem, required):
            f06, log = directory / (stem + ".f06"), directory / (stem + ".log")
            if not f06.is_file() or not log.is_file():
                return False
            text = f06.read_text(errors="replace")
            log_text = log.read_text(errors="replace")
            return (
                "END OF JOB" in text
                and "USER FATAL MESSAGE" not in text
                and "SYSTEM FATAL MESSAGE" not in text
                and bool(re.search(r"Analysis\\s+complete\\s+0\\b", log_text))
                and all((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in required)
            )


        def run_one(job, settings):
            directory = checked_path(REMOTE_ROOT, job["relative_case"])
            scratch = checked_path(SCRATCH_ROOT, job["relative_case"])
            directory.mkdir(parents=True, exist_ok=True)
            scratch.mkdir(parents=True, exist_ok=True)
            deck = job["deck"]
            if Path(deck).name != deck or not deck.endswith(".bdf"):
                raise ValueError("A single BDF basename is required.")
            stem = Path(deck).stem
            required = job.get("required", [stem + ".op2"])
            state_file = directory / "solver_state.json"
            started = time.time()
            state = dict(
                status="QUEUED",
                node=NODE,
                relative_case=job["relative_case"],
                deck=deck,
                started_epoch=started,
                smp=settings["smp"],
                pid=os.getpid(),
            )
            state_file.write_text(json.dumps(state, indent=2) + "\\n")
            lock_file = REMOTE_ROOT / "resource.lock"
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            while True:
                with lock_file.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    active = []
                    for path in REMOTE_ROOT.rglob("solver_state.json"):
                        try:
                            record = json.loads(path.read_text())
                        except (OSError, ValueError):
                            continue
                        if record.get("status") == "RUNNING":
                            active.append(record)
                    threads = sum(s.get("smp", 1) for s in active)
                    tokens = sum(s.get("smp", 1) for s in active if s.get("smp", 1) > 1) + (
                        settings["smp"] if settings["smp"] > 1 else 0
                    )
                    if threads + settings["smp"] <= MAX_THREADS and len(active) < 32 and tokens <= MAX_TOKENS:
                        state["status"] = "RUNNING"
                        state["started_epoch"] = time.time()
                        state_file.write_text(json.dumps(state, indent=2) + "\\n")
                        break
                time.sleep(5)
            nastran_cmd = (
                f"{{ENV_PREFIX}}{{shlex.quote(settings['nastran_bin'])}} {{shlex.quote(deck)}} "
                f"batch=no scr=yes old=no news=no sdir={{shlex.quote(str(scratch))}} "
                f"smp={{int(settings['smp'])}} memory={{shlex.quote(settings['memory'])}}"
            )
            with (directory / "launcher.log").open("w") as stream:
                try:
                    process = subprocess.Popen(
                        ["bash", "-c", nastran_cmd],
                        cwd=str(directory),
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    code = process.wait(timeout=settings["timeout_seconds"])
                    passed = code == 0 and native_status(directory, stem, required)
                    state.update(status="PASS" if passed else "FAIL", returncode=code)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    state.update(status="TIMEOUT", returncode=None)
                except OSError as error:
                    state.update(status="FAIL", reason=str(error), returncode=None)
            state.update(
                elapsed_s=time.time() - state["started_epoch"],
                queued_s=state["started_epoch"] - started,
                finished_epoch=time.time(),
            )
            state_file.write_text(json.dumps(state, indent=2) + "\\n")
            return state


        def main():
            parser = argparse.ArgumentParser()
            parser.add_argument("--manifest", required=True)
            args = parser.parse_args()
            manifest = Path(args.manifest).resolve()
            if REMOTE_ROOT not in manifest.parents:
                raise ValueError("Manifest must remain below node root.")
            data = json.loads(manifest.read_text())
            settings = data["settings"]
            workers = int(settings["workers"])
            smp = int(settings["smp"])
            if workers < 1 or smp < 1 or workers * smp > MAX_THREADS or workers > 32:
                raise ValueError(f"Node {{NODE}} thread budget exceeded: {{workers}}*{{smp}} > {{MAX_THREADS}}")
            if smp > 1 and workers * smp > MAX_TOKENS:
                raise ValueError(f"Node {{NODE}} token budget exceeded: {{workers}}*{{smp}} > {{MAX_TOKENS}}")
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_one, job, settings) for job in data["tasks"]]
                for future in concurrent.futures.as_completed(futures):
                    results.append(future.result())
                    manifest.with_suffix(".status.json").write_text(json.dumps(results, indent=2) + "\\n")
            return 0 if all(s["status"] == "PASS" for s in results) else 1


        if __name__ == "__main__":
            raise SystemExit(main())
        '''
    )


class NodeClient:
    """SSH/SFTP client scoped to either node 6002 or 3389."""

    def __init__(self, node: str, *, password_env: str = "MA37B_SSH_PASSWORD"):
        import paramiko

        require(node in NODE_SPECS, f"Unknown compute node: {node}")
        password = os.environ.get(password_env)
        if not password:
            raise RuntimeError(f"Set {password_env} in the process environment.")
        self.node = node
        self.spec = NODE_SPECS[node]
        self.client = paramiko.SSHClient()
        self.client.load_system_host_keys()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.client.connect(
            self.spec["host"],
            port=int(self.spec["port"]),
            username=self.spec["username"],
            password=password,
            look_for_keys=False,
            allow_agent=False,
            timeout=30,
        )
        transport = self.client.get_transport()
        if transport is not None:
            transport.set_keepalive(30)
        self.sftp = self.client.open_sftp()

    def remote_path(self, relative: str) -> str:
        path = PurePosixPath(relative)
        require(not path.is_absolute() and ".." not in path.parts and str(path) != ".", f"Invalid relative path: {relative}")
        return posixpath.join(self.spec["remote_root"], str(path))

    def command(self, cmd: str, *, timeout: int = 120) -> str:
        _, stdout, stderr = self.client.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        require(code == 0, f"[{self.node}] command failed ({code}): {err[-1000:]} {out[-500:]}")
        return out

    def mkdir(self, relative: str) -> None:
        self.command("mkdir -p " + shlex.quote(self.remote_path(relative)))

    def upload(self, local: Path, relative: str) -> None:
        local = Path(local).resolve()
        require(local.is_file(), f"Missing local file: {local}")
        target = self.remote_path(relative)
        self.command("mkdir -p " + shlex.quote(posixpath.dirname(target)))
        tmp = target + ".upload"
        self.sftp.put(str(local), tmp)
        self.sftp.posix_rename(tmp, target)

    def upload_text(self, text: str, relative: str) -> None:
        target = self.remote_path(relative)
        self.command("mkdir -p " + shlex.quote(posixpath.dirname(target)))
        tmp = target + ".upload"
        with self.sftp.open(tmp, "wb") as stream:
            stream.write(text.encode("utf-8"))
        self.sftp.posix_rename(tmp, target)

    def download(self, relative: str, local: Path) -> None:
        local = output_path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".download")
        self.sftp.get(self.remote_path(relative), str(tmp))
        tmp.replace(local)

    def read_json(self, relative: str) -> dict[str, Any]:
        with self.sftp.open(self.remote_path(relative), "r") as stream:
            return json.loads(stream.read().decode("utf-8"))

    def stat_size(self, relative: str) -> int | None:
        try:
            return int(self.sftp.stat(self.remote_path(relative)).st_size)
        except FileNotFoundError:
            return None

    def close(self) -> None:
        self.sftp.close()
        self.client.close()


def _upload_deck_closure(client: NodeClient, local_root: Path, relative_prefix: str, deck_path: Path, seen: set[Path]) -> None:
    deck_path = deck_path.resolve()
    require(local_root == deck_path or local_root in deck_path.parents, f"INCLUDE escaped {local_root}: {deck_path}")
    if deck_path in seen:
        return
    seen.add(deck_path)
    rel = posixpath.join(relative_prefix, deck_path.relative_to(local_root).as_posix())
    client.upload(deck_path, rel)
    if deck_path.suffix.lower() == ".bdf":
        text = deck_path.read_text(encoding="ascii", errors="ignore")
        for inc in re.findall(r"INCLUDE\s+'([^']+)'", text, re.I):
            _upload_deck_closure(client, local_root, relative_prefix, deck_path.parent / inc, seen)


def submit_batch(
    node: str,
    local_root: Path,
    relative_prefix: str,
    tasks: list[dict[str, Any]],
    batch_name: str,
    *,
    smp: int,
    memory: str = "12gb",
    max_workers: int | None = None,
    timeout_seconds: int = 10800,
    skip_upload: bool = False,
) -> dict[str, Any]:
    """Upload deck closures + worker script and launch a detached Nastran batch on node."""
    local_root = Path(local_root).resolve()
    budget = validate_node_budget(node, len(tasks), smp, max_workers=max_workers)
    spec = NODE_SPECS[node]
    client = NodeClient(node)
    try:
        if not skip_upload:
            seen: set[Path] = set()
            for task in tasks:
                rel = task["relative_case"]
                # Refuse to overwrite an active job
                try:
                    prev = client.read_json(rel + "/solver_state.json")
                except FileNotFoundError:
                    prev = {}
                require(prev.get("status") not in ("QUEUED", "RUNNING"), f"[{node}] Case already active: {rel}")
                sub_rel = PurePosixPath(rel).relative_to(relative_prefix)
                local_dir = local_root.joinpath(*sub_rel.parts)
                _upload_deck_closure(client, local_root, relative_prefix, local_dir / task["deck"], seen)
                for op4 in sorted(local_dir.glob("*_replay.op4")):
                    _upload_deck_closure(client, local_root, relative_prefix, op4, seen)
        worker_rel = posixpath.join(relative_prefix, f"dual_worker_{node}.py")
        client.upload_text(render_remote_worker(node), worker_rel)
        manifest = {
            "node": node,
            "tasks": tasks,
            "settings": {
                "workers": budget["workers"],
                "smp": budget["smp"],
                "memory": memory,
                "nastran_bin": spec["nastran_bin"],
                "timeout_seconds": int(timeout_seconds),
            },
        }
        manifest_rel = posixpath.join(relative_prefix, "batches", f"{batch_name}.json")
        client.upload_text(json.dumps(manifest, indent=2) + "\n", manifest_rel)
        log_rel = posixpath.join(relative_prefix, "batches", f"{batch_name}.log")
        python_bin = spec["python_bin"]
        worker_abs = client.remote_path(worker_rel)
        manifest_abs = client.remote_path(manifest_rel)
        log_abs = client.remote_path(log_rel)
        cmd = (
            f"mkdir -p {shlex.quote(posixpath.dirname(log_abs))}; "
            f"nohup {shlex.quote(python_bin)} -B {shlex.quote(worker_abs)} "
            f"--manifest {shlex.quote(manifest_abs)} > {shlex.quote(log_abs)} 2>&1 < /dev/null & "
            f"pid=$!; echo $pid"
        )
        pid = int(client.command(cmd).strip().splitlines()[-1])
        return {
            "status": "SUBMITTED",
            "node": node,
            "pid": pid,
            "batch": batch_name,
            "manifest": manifest_rel,
            "task_count": len(tasks),
            "budget": budget,
        }
    finally:
        client.close()


def collect_batch(
    node: str,
    local_root: Path,
    relative_prefix: str,
    tasks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Query solver_state.json for tasks on node and download finished artifacts."""
    local_root = Path(local_root).resolve()
    client = NodeClient(node)
    results: list[dict[str, Any]] = []
    try:
        for task in tasks:
            rel = task["relative_case"]
            sub_rel = PurePosixPath(rel).relative_to(relative_prefix)
            local_dir = local_root.joinpath(*sub_rel.parts)
            try:
                state = client.read_json(rel + "/solver_state.json")
            except FileNotFoundError:
                results.append({"relative_case": rel, "node": node, "status": "NOT_STARTED"})
                continue
            status = state.get("status")
            if status in ("PASS", "FAIL", "TIMEOUT"):
                stem = Path(task["deck"]).stem
                names = list(
                    dict.fromkeys(
                        [stem + ext for ext in (".f06", ".f04", ".log", ".op2")]
                        + ["solver_state.json", "launcher.log"]
                        + list(task.get("required", []))
                    )
                )
                for name in names:
                    size = client.stat_size(rel + "/" + name)
                    if size is None:
                        continue
                    dst = local_dir / name
                    if name == "solver_state.json" or not dst.is_file() or dst.stat().st_size != size:
                        client.download(rel + "/" + name, dst)
            results.append(state)
        return results
    finally:
        client.close()
