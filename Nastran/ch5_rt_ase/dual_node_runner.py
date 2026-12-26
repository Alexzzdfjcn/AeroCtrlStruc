"""Dual-node (6002 + 3389) MSC Nastran dispatcher for m6_symmetric_c5_closing.

Strictly enforces:
- Node 6002: /home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE (max_parallel_tokens=32)
- Node 3389: /home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE_sym (STRICT workers*smp <= 64)
"""
from __future__ import annotations

import json
import posixpath
import shlex
import textwrap
from pathlib import Path, PurePosixPath
from typing import Any

from Nastran.ch5_rt_ase.config import output_path, require
from Nastran.rt_common.cluster import (
    ClusterNodeClient,
    DEFAULT_MAX_PARALLEL_TOKENS,
    effective_max_parallel_tokens,
    effective_max_threads,
    get_node_spec,
    get_ssh_password,
    upload_deck_closure as _rt_upload_deck_closure,
    validate_node_budget as _validate_node_budget,
)

_NODE_KEYS = (
    "node",
    "host",
    "port",
    "username",
    "remote_root",
    "remote_scratch_root",
    "nastran_bin",
    "env_script",
    "python_bin",
    "max_total_threads",
    "max_parallel_tokens",
    "max_workers",
)
NODE_SPECS: dict[str, dict[str, Any]] = {
    node: {k: spec.get(k) for k in _NODE_KEYS}
    for node, spec in (
        ("6002", get_node_spec("6002", profile="ch5")),
        ("3389", get_node_spec("3389", profile="ch5_sym")),
    )
}


def node_specs(profile: str = "ch5_sym") -> dict[str, dict[str, Any]]:
    """Resolve an isolated profile without mutating legacy module constants."""
    require(profile in ("ch5_sym", "ch5_v2"), "Unsupported Chapter 5 remote profile.")
    if profile == "ch5_sym":
        return NODE_SPECS
    return {node: get_node_spec(node, profile=profile) for node in NODE_SPECS}


def validate_node_budget(node: str, jobs: int, smp: int, max_workers: int | None = None, *, profile: str = "ch5_sym") -> dict[str, int]:
    """Validate and compute safe concurrent workers & thread count for a node."""
    require(node in NODE_SPECS, f"Unknown compute node: {node}")
    return _validate_node_budget(
        node_specs(profile)[node],
        jobs,
        smp,
        max_workers=max_workers,
        default_max_parallel_tokens=DEFAULT_MAX_PARALLEL_TOKENS,
    )


def render_remote_worker(node: str, *, profile: str = "ch5_sym") -> str:
    """Render a standalone stdlib worker script tailored to node 6002 or 3389."""
    spec = node_specs(profile)[node]
    max_threads = effective_max_threads(spec)
    max_tokens = effective_max_parallel_tokens(spec)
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
        import shutil
        import signal
        import subprocess
        import time
        from pathlib import Path

        NODE = {node!r}
        REMOTE_ROOT = Path({spec["remote_root"]!r})
        SCRATCH_ROOT = Path({spec["remote_scratch_root"]!r})
        MAX_THREADS = {max_threads}
        MAX_TOKENS = {max_tokens}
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
                finally:
                    shutil.rmtree(scratch, ignore_errors=True)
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


class NodeClient(ClusterNodeClient):
    """SSH/SFTP client scoped to either node 6002 or 3389."""

    def __init__(self, node: str, *, password_env: str = "MA37B_SSH_PASSWORD", profile: str = "ch5_sym"):
        require(node in NODE_SPECS, f"Unknown compute node: {node}")
        spec = node_specs(profile)[node]
        password = get_ssh_password((password_env,))
        super().__init__(
            spec,
            remote_root=spec["remote_root"],
            password=password,
            host_key_policy="auto",
            timeout=30,
            keepalive=30,
            local_output_guard=(lambda p: output_path(p, {"schema": "ch5_rt_ase_v2"})) if profile == "ch5_v2" else output_path,
        )
        self.node = node
        self.spec = spec


def _upload_deck_closure(client: NodeClient, local_root: Path, relative_prefix: str, deck_path: Path, seen: set[Path]) -> None:
    _rt_upload_deck_closure(client, local_root, relative_prefix, deck_path, seen)


def _validate_v2_paths(local_root, relative_prefix, tasks):
    root = output_path(local_root, {"schema": "ch5_rt_ase_v2"})
    prefix = PurePosixPath(relative_prefix)
    require(not prefix.is_absolute() and '..' not in prefix.parts, "Remote prefix escapes v2 root.")
    for task in tasks:
        rel = PurePosixPath(task['relative_case'])
        require(not rel.is_absolute() and '..' not in rel.parts, "Task escapes v2 root.")
        sub = rel.relative_to(prefix)
        output_path(root.joinpath(*sub.parts), {"schema": "ch5_rt_ase_v2"})
        names = [task['deck'], *task.get('required', [])]
        require(all(PurePosixPath(n).name == n and '\\' not in n for n in names), "Task requires file basenames.")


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
    run: bool = False,
    solver_enabled: bool = True,
    profile: str = "ch5_sym",
) -> dict[str, Any]:
    """Upload deck closures + worker script and launch a detached Nastran batch on node."""
    require(run and solver_enabled, "Remote Nastran submission requires explicit --run and solver_enabled=true.")
    require(bool(tasks), "At least one task is required for batch submission.")
    local_root = Path(local_root).resolve()
    if profile == "ch5_v2":
        _validate_v2_paths(local_root, relative_prefix, tasks)
    budget = validate_node_budget(node, len(tasks), smp, max_workers=max_workers, profile=profile)
    spec = node_specs(profile)[node]
    client = NodeClient(node, profile=profile) if profile != "ch5_sym" else NodeClient(node)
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
        client.upload_text(render_remote_worker(node, profile=profile), worker_rel)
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
    *, profile: str = "ch5_sym",
) -> list[dict[str, Any]]:
    """Query solver_state.json for tasks on node and download finished artifacts."""
    local_root = Path(local_root).resolve()
    if profile == "ch5_v2":
        _validate_v2_paths(local_root, relative_prefix, tasks)
    client = NodeClient(node, profile=profile) if profile != "ch5_sym" else NodeClient(node)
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
                required_names = list(
                    dict.fromkeys(
                        [stem + ".f06", stem + ".log"]
                        + [n for n in task.get("required", []) if n != "solver_state.json"]
                    )
                )
                optional_names = [
                    n for n in (stem + ".f04", stem + ".op2", "launcher.log")
                    if n not in required_names and n != "solver_state.json"
                ]
                remote_sizes = {
                    name: client.stat_size(rel + "/" + name)
                    for name in required_names + optional_names
                }
                if status == "PASS":
                    missing_req = [
                        name for name in required_names
                        if remote_sizes.get(name) is None or int(remote_sizes[name]) <= 0
                    ]
                    if missing_req:
                        state = dict(
                            state,
                            status="FAIL",
                            reason=f"Missing required remote output(s): {', '.join(missing_req)}",
                        )
                        status = "FAIL"

                local_state_path = local_dir / "solver_state.json"
                same_run = False
                if local_state_path.is_file():
                    try:
                        prev_local = json.loads(local_state_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        prev_local = {}
                    epochs_match = (
                        prev_local.get("status") == status
                        and prev_local.get("started_epoch") is not None
                        and prev_local.get("started_epoch") == state.get("started_epoch")
                        and prev_local.get("finished_epoch") is not None
                        and prev_local.get("finished_epoch") == state.get("finished_epoch")
                    )
                    req_local_complete = all(
                        remote_sizes.get(name) is None
                        or ((local_dir / name).is_file() and (local_dir / name).stat().st_size == remote_sizes[name])
                        for name in required_names
                    )
                    same_run = bool(epochs_match and req_local_complete)

                if not same_run and local_state_path.is_file():
                    # Invalidate local state marker before downloading artifacts so an interrupted OP4 transfer forces retry.
                    local_state_path.unlink(missing_ok=True)

                for name in required_names:
                    size = remote_sizes.get(name)
                    if size is None:
                        continue
                    dst = local_dir / name
                    if not same_run or not dst.is_file() or dst.stat().st_size != size:
                        client.download(rel + "/" + name, dst)
                    require(
                        dst.is_file() and dst.stat().st_size == size,
                        f"[{node}] Incomplete download for required file {rel}/{name}",
                    )

                for name in optional_names:
                    size = remote_sizes.get(name)
                    if size is None:
                        continue
                    dst = local_dir / name
                    if not same_run or not dst.is_file() or dst.stat().st_size != size:
                        client.download(rel + "/" + name, dst)

                # Commit local solver_state.json last, only after all required artifacts are verified on disk.
                resolved_state = local_state_path.resolve()
                require(local_root in resolved_state.parents, f"State path escaped {local_root}: {resolved_state}")
                local_dir.mkdir(parents=True, exist_ok=True)
                if "reason" in state and status == "FAIL":
                    resolved_state.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                elif client.stat_size(rel + "/solver_state.json") is not None:
                    client.download(rel + "/solver_state.json", local_state_path)
                else:
                    resolved_state.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            results.append(state)
        return results
    finally:
        client.close()
