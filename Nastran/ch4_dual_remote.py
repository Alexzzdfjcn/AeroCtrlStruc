"""Dual-node (3389 + 6002) detached nohup MSC Nastran dispatcher for Chapter 4 v2.

Reuses Nastran.rt_common.cluster for node registry, budget caps, and Paramiko SSH/SFTP,
and embeds read_op4_numpy / compact_native_basis_op4 from Nastran.ch4_aero_static for
server-side native_basis.op4 -> native_basis_compact.npz compaction.
"""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import os
import posixpath
import re
import shlex
import tarfile
import tempfile
import textwrap
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping

from Nastran.ch4_aero_static import compact_native_basis_op4, read_op4_numpy
from Nastran.ch4_config import ch4_v2_output_path, get_ch4_v2_node_spec
from Nastran.rt_common.cluster import (
    ClusterNodeClient,
    DEFAULT_MAX_PARALLEL_TOKENS,
    DEFAULT_PASSWORD_ENVS,
    effective_max_parallel_tokens,
    effective_max_threads,
    get_ssh_password,
    validate_node_budget,
)

CH4_DUAL_NODES: tuple[str, ...] = ("3389", "6002")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_DEFAULT_DOWNLOAD_PATTERNS: tuple[str, ...] = (
    "*.f06",
    "*.log",
    "gaf_*.op4",
    "native_basis_compact.npz",
    "solver_state.json",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_safe_token(value: str) -> bool:
    return bool(value) and value not in (".", "..") and bool(_SAFE_TOKEN_RE.match(value))


def get_ch4_node_spec(node: str, *, path: str | Path | None = None) -> dict[str, Any]:
    """Return a copy of the ch4_v2 node specification for node 3389 or 6002."""
    key = str(node)
    _require(key in CH4_DUAL_NODES, f"Unsupported Ch4 v2 compute node: {node!r} (expected {CH4_DUAL_NODES})")
    return get_ch4_v2_node_spec(key, path=path)


def validate_ch4_node_budget(
    node: str,
    jobs: int,
    smp: int = 1,
    *,
    max_workers: int | None = None,
    max_licenses: int | None = None,
    path: str | Path | None = None,
) -> dict[str, int]:
    """Validate and compute safe concurrent workers and threads for a Ch4 v2 compute node."""
    spec = get_ch4_node_spec(node, path=path)
    spec_lic = spec.get("max_licenses")
    eff_lic = max_licenses
    if spec_lic is not None:
        eff_lic = int(spec_lic) if eff_lic is None else min(eff_lic, int(spec_lic))
    return validate_node_budget(
        spec,
        jobs,
        smp,
        max_workers=max_workers,
        max_licenses=eff_lic,
        default_max_parallel_tokens=DEFAULT_MAX_PARALLEL_TOKENS,
    )


def validate_ch4_jobs(
    batch_name: str,
    jobs: Iterable[Mapping[str, Any]],
    *,
    default_compact_op4: bool = True,
) -> dict[str, Any]:
    """Validate batch_name and normalize Ch4 remote job definitions."""
    _require(isinstance(batch_name, str) and _is_safe_token(batch_name), f"Unsafe batch name: {batch_name!r}")
    seen: set[str] = set()
    seen_dirs: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    for raw in jobs:
        jid = str(raw["id"])
        _require(_is_safe_token(jid), f"Unsafe job id: {jid!r}")
        _require(jid not in seen, f"Duplicate job id in manifest: {jid}")
        rel_dir = str(raw["rel_dir"]).replace("\\", "/").strip("/")
        _require(
            bool(rel_dir)
            and not rel_dir.startswith("/")
            and ":" not in rel_dir
            and ".." not in rel_dir.split("/")
            and "." not in rel_dir.split("/"),
            f"Unsafe job rel_dir: {raw['rel_dir']!r}",
        )
        _require(rel_dir not in seen_dirs, f"Duplicate job rel_dir in manifest: {rel_dir}")
        bdf = str(raw["bdf"])
        _require(
            bool(bdf)
            and "/" not in bdf
            and "\\" not in bdf
            and bdf.lower().endswith(".bdf")
            and _is_safe_token(bdf),
            f"Job BDF must be a safe local .bdf basename: {bdf!r}",
        )
        stage = int(raw.get("stage", 0))
        _require(stage >= 0, f"Job stage must be nonnegative: {stage}")
        num_modes = int(raw.get("num_modes", 36))
        _require(num_modes >= 7, f"num_modes must include 6 rigid + >=1 elastic mode: {num_modes}")
        outputs = list(raw.get("required_outputs", [".op2"]))
        _require(
            all(
                isinstance(ext, str)
                and bool(ext)
                and "/" not in ext
                and "\\" not in ext
                and ext not in (".", "..")
                for ext in outputs
            ),
            f"Unsafe required_outputs for job {jid}: {outputs!r}",
        )
        seen.add(jid)
        seen_dirs.add(rel_dir)
        cleaned.append(
            {
                "id": jid,
                "rel_dir": rel_dir,
                "bdf": bdf,
                "stage": stage,
                "required_outputs": outputs,
                "compact_op4": bool(raw.get("compact_op4", default_compact_op4)),
                "num_modes": num_modes,
            }
        )
    return {"batch_name": batch_name, "jobs": cleaned}


def shard_jobs_across_nodes(
    jobs: Iterable[Mapping[str, Any]],
    nodes: Iterable[str] = CH4_DUAL_NODES,
    *,
    smp: int | Mapping[str, int] = 1,
    max_workers_by_node: Mapping[str, int] | None = None,
    weights: Mapping[str, float] | None = None,
    group_key: Callable[[dict[str, Any]], str] | None = None,
    path: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically shard jobs across nodes, keeping related groups together.

    When group_key is omitted and jobs contain multiple stages (>1 unique stage),
    jobs sharing the same rel_dir parent (or rel_dir when depth==1) are kept on one node
    so stage dependencies remain local to the same server.
    """
    node_list = [str(n) for n in nodes]
    _require(bool(node_list), "At least one compute node is required for sharding.")
    _require(len(set(node_list)) == len(node_list), f"Duplicate nodes in sharding list: {node_list}")
    for n in node_list:
        get_ch4_node_spec(n, path=path)

    job_list = [dict(j) for j in jobs]
    shards: dict[str, list[dict[str, Any]]] = {n: [] for n in node_list}
    if not job_list:
        return shards
    if len(node_list) == 1:
        shards[node_list[0]] = job_list
        return shards

    node_weights: dict[str, float] = {}
    for n in node_list:
        if weights is not None and n in weights:
            w = float(weights[n])
            _require(w > 0.0, f"Node sharding weight must be positive for {n}: {w}")
            node_weights[n] = w
        else:
            node_smp = int(smp[n]) if isinstance(smp, Mapping) else int(smp)
            mw = max_workers_by_node.get(n) if max_workers_by_node is not None else None
            budget = validate_ch4_node_budget(n, len(job_list), node_smp, max_workers=mw, path=path)
            node_weights[n] = float(max(1, budget["workers"]))

    if group_key is None:
        stages = {int(j.get("stage", 0)) for j in job_list}
        if len(stages) > 1:
            def _default_group(j: dict[str, Any]) -> str:
                parts = PurePosixPath(str(j["rel_dir"]).replace("\\", "/")).parts
                return "/".join(parts[:-1]) if len(parts) > 1 else str(j["rel_dir"])
            key_fn: Callable[[dict[str, Any]], str] = _default_group
        else:
            key_fn = lambda j: str(j["id"])
    else:
        key_fn = group_key

    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for j in job_list:
        gk = str(key_fn(j))
        if gk not in grouped:
            grouped[gk] = []
            order.append(gk)
        grouped[gk].append(j)

    # Sort groups descending by size (stable on original insertion order) for balanced greedy assignment.
    ordered_groups = sorted(
        [(gk, grouped[gk]) for gk in order],
        key=lambda item: (-len(item[1]), order.index(item[0])),
    )
    loads = {n: 0 for n in node_list}
    for _, grp_jobs in ordered_groups:
        target = min(node_list, key=lambda n: (loads[n] / node_weights[n], node_list.index(n)))
        shards[target].extend(grp_jobs)
        loads[target] += len(grp_jobs)
    return shards


def collect_job_closure(
    local_batch_dir: str | Path,
    jobs: Iterable[Mapping[str, Any]],
) -> list[Path]:
    """Collect all BDF decks, recursive INCLUDE closures, and replay OP4 files strictly within local_batch_dir."""
    root = Path(local_batch_dir).resolve()
    _require(root.is_dir(), f"Missing local batch directory: {root}")
    collected: set[Path] = set()

    def _visit(file_path: Path) -> None:
        resolved = file_path.resolve()
        _require(resolved.is_file(), f"Missing input file for remote job: {resolved}")
        _require(root in resolved.parents, f"Remote input file escaped batch root {root}: {resolved}")
        if resolved in collected:
            return
        collected.add(resolved)
        if resolved.suffix.lower() == ".bdf":
            text = resolved.read_text(encoding="ascii", errors="ignore")
            for inc in re.findall(r"INCLUDE\s+'([^']+)'", text, re.I):
                _visit(resolved.parent / inc)
            for inp4 in re.findall(r"ASSIGN\s+INPUT4\s*=\s*'([^']+)'", text, re.I):
                candidate = resolved.parent / inp4
                if candidate.is_file():
                    _visit(candidate)

    for job in jobs:
        rel_dir = str(job["rel_dir"]).replace("\\", "/")
        deck_dir = (root / Path(*PurePosixPath(rel_dir).parts)).resolve()
        _require(deck_dir == root or root in deck_dir.parents, f"Job dir escaped {root}: {rel_dir}")
        _visit(deck_dir / str(job["bdf"]))
        for replay in sorted(deck_dir.glob("*_replay.op4")):
            _visit(replay)

    return sorted(collected, key=lambda p: p.relative_to(root).as_posix())


_REMOTE_WORKER_BODY = textwrap.dedent(
    '''\
    """Detached nohup MSC Nastran worker pool for Chapter 4 v2 dual-node execution."""
    import argparse
    import concurrent.futures
    import json
    import os
    import re
    import shlex
    import shutil
    import signal
    import subprocess
    import sys
    import threading
    import time
    from pathlib import Path

    NODE = __NODE_REPR__
    REMOTE_ROOT = Path(__REMOTE_ROOT_REPR__)
    SCRATCH_ROOT = Path(__SCRATCH_ROOT_REPR__)
    MAX_THREADS = __MAX_THREADS__
    MAX_TOKENS = __MAX_TOKENS__
    MAX_LICENSES = __MAX_LICENSES__
    ENV_SCRIPT = __ENV_SCRIPT_REPR__


    def _atomic_write_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
        tmp.replace(path)


    def _pid_alive(pid) -> bool:
        if not isinstance(pid, int) or pid <= 0:
            return False
        if os.name == "posix":
            if Path("/proc").is_dir():
                return Path(f"/proc/{pid}").exists()
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False
        return pid == os.getpid()


    def compact_valid(path: Path, num_modes: int = 36, n_ctrl: int = 3) -> bool:
        import numpy as np
        try:
            with np.load(path, allow_pickle=False) as d:
                n = num_modes + n_ctrl
                return (
                    d["MHH"].shape == (n, n)
                    and d["KHH"].shape == (n, n)
                    and d["EPHI"].shape == (n_ctrl, n)
                    and d["erows"].shape == (n_ctrl,)
                    and d["phdh_sample"].shape == (len(d["sample_idx"]), num_modes)
                    and int(np.linalg.matrix_rank(d["EPHI"][:, num_modes:])) == n_ctrl
                    and all(np.isfinite(d[k]).all() for k in d.files)
                )
        except (OSError, ValueError, KeyError):
            return False


    def job_passed(job_dir: Path, stem: str, required_exts: list, compact_op4: bool = True, num_modes: int = 36) -> bool:
        f06 = job_dir / f"{stem}.f06"
        log = job_dir / f"{stem}.log"
        if not (f06.is_file() and log.is_file()):
            return False
        for ext in required_exts:
            p = job_dir / f"{stem}{ext}" if ext.startswith(".") else job_dir / ext
            if ext == "native_basis.op4" and compact_op4 and not p.is_file():
                if compact_valid(job_dir / "native_basis_compact.npz", num_modes):
                    continue
            if not (p.is_file() and p.stat().st_size > 0):
                return False
        f06_txt = f06.read_text(encoding="utf-8", errors="replace")
        log_txt = log.read_text(encoding="utf-8", errors="replace")
        f06_u = f06_txt.upper()
        log_u = log_txt.upper()
        has_fatal = (
            "USER FATAL MESSAGE" in f06_u
            or "SYSTEM FATAL MESSAGE" in f06_u
            or "USER FATAL MESSAGE" in log_u
            or "SYSTEM FATAL MESSAGE" in log_u
        )
        return (
            "END OF JOB" in f06_u
            and not has_fatal
            and bool(re.search(r"Analysis\\s+complete\\s+0\\b", log_txt, re.I))
        )


    def _acquire_slot(state_file: Path, state: dict, smp: int) -> None:
        if os.name != "posix":
            state["status"] = "RUNNING"
            state["started_epoch"] = time.time()
            _atomic_write_json(state_file, state)
            return
        import fcntl

        lock_file = REMOTE_ROOT / "resource.lock"
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        while True:
            with lock_file.open("a", encoding="utf-8") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                active = []
                for path in REMOTE_ROOT.rglob("solver_state.json"):
                    if path == state_file:
                        continue
                    try:
                        rec = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if rec.get("status") == "RUNNING" and _pid_alive(rec.get("pid")):
                        active.append(rec)
                threads = sum(int(s.get("smp", 1)) for s in active)
                tokens = sum(int(s.get("smp", 1)) for s in active if int(s.get("smp", 1)) > 1) + (
                    smp if smp > 1 else 0
                )
                within_tokens = True if MAX_TOKENS is None else (tokens <= MAX_TOKENS)
                if threads + smp <= MAX_THREADS and len(active) < MAX_LICENSES and within_tokens:
                    state["status"] = "RUNNING"
                    state["started_epoch"] = time.time()
                    _atomic_write_json(state_file, state)
                    return
            time.sleep(2.0)


    def _build_nastran_cmd(nastran_bin: str, bdf: str, stem: str, sdir: Path, memory: str, smp: int) -> list:
        base_args = [
            nastran_bin,
            bdf,
            f"out={stem}",
            "batch=no",
            "scr=yes",
            "old=no",
            "news=no",
            f"sdir={sdir}",
            f"memory={memory}",
            f"smp={int(smp)}",
        ]
        if ENV_SCRIPT:
            joined = " ".join(shlex.quote(a) for a in base_args)
            return ["bash", "-c", f"source {shlex.quote(ENV_SCRIPT)} && exec {joined}"]
        return base_args


    def run_one(job: dict, batch_dir: Path, nastran_bin: str, scratch_root: Path, smp: int, memory: str, timeout: int) -> dict:
        jdir = (batch_dir / job["rel_dir"]).resolve()
        batch_resolved = batch_dir.resolve()
        if jdir != batch_resolved and batch_resolved not in jdir.parents:
            raise ValueError(f"Job directory escaped batch root: {job['rel_dir']}")
        bdf = job["bdf"]
        stem = Path(bdf).stem
        req = list(job.get("required_outputs", [".op2"]))
        compact = bool(job.get("compact_op4", True))
        num_modes = int(job.get("num_modes", 36))
        state_file = jdir / "solver_state.json"
        queued_epoch = time.time()

        def finish_basis() -> None:
            native = jdir / "native_basis.op4"
            if compact and native.is_file():
                out = jdir / "native_basis_compact.npz"
                subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--compact-op4",
                     str(native), str(out), str(num_modes), "3"],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if not compact_valid(out, num_modes, 3):
                    raise ValueError("Compact native basis validation failed")
                native.unlink()

        if job_passed(jdir, stem, req, compact, num_modes):
            try:
                finish_basis()
                now = time.time()
                res = {
                    "id": job["id"],
                    "node": NODE,
                    "rel_dir": job["rel_dir"],
                    "bdf": bdf,
                    "status": "REUSED_PASS",
                    "smp": int(smp),
                    "pid": os.getpid(),
                    "started_epoch": now,
                    "finished_epoch": now,
                    "elapsed_s": 0.0,
                    "queued_s": 0.0,
                    "returncode": 0,
                    "message": "",
                }
            except Exception as exc:
                now = time.time()
                res = {
                    "id": job["id"],
                    "node": NODE,
                    "rel_dir": job["rel_dir"],
                    "bdf": bdf,
                    "status": "FAIL",
                    "smp": int(smp),
                    "pid": os.getpid(),
                    "started_epoch": now,
                    "finished_epoch": now,
                    "elapsed_s": 0.0,
                    "queued_s": 0.0,
                    "returncode": None,
                    "message": str(exc),
                }
            _atomic_write_json(state_file, res)
            return res

        state = {
            "id": job["id"],
            "node": NODE,
            "rel_dir": job["rel_dir"],
            "bdf": bdf,
            "status": "QUEUED",
            "smp": int(smp),
            "pid": os.getpid(),
            "queued_epoch": queued_epoch,
            "started_epoch": None,
            "finished_epoch": None,
            "elapsed_s": 0.0,
            "queued_s": 0.0,
            "returncode": None,
            "message": "",
        }
        _atomic_write_json(state_file, state)
        _acquire_slot(state_file, state, int(smp))

        sdir = scratch_root / job["id"]
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)
        sdir.mkdir(parents=True, exist_ok=True)

        for ext in (".f06", ".f04", ".log", ".op2", ".xdb", ".DBALL", ".MASTER", ".plt", ".pch"):
            p = jdir / f"{stem}{ext}"
            if p.is_file():
                p.unlink()
        (jdir / "native_basis_compact.npz").unlink(missing_ok=True)
        for f in jdir.glob("*.op4"):
            if not f.name.endswith("_replay.op4"):
                f.unlink()

        cmd = _build_nastran_cmd(nastran_bin, bdf, stem, sdir, memory, int(smp))
        t0 = time.monotonic()
        popen_kwargs = {
            "cwd": str(jdir),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
            try:
                out_txt, err_txt = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    proc.terminate()
                try:
                    proc.communicate(timeout=30)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        proc.kill()
                    proc.communicate()
                elapsed = time.monotonic() - t0
                state.update(
                    status="TIMEOUT",
                    returncode=None,
                    elapsed_s=round(elapsed, 2),
                    queued_s=round((state["started_epoch"] or queued_epoch) - queued_epoch, 2),
                    finished_epoch=time.time(),
                    message=f"Timed out after {timeout}s",
                )
                _atomic_write_json(state_file, state)
                return state
            elapsed = time.monotonic() - t0
            passed = job_passed(jdir, stem, req, compact, num_modes)
            if proc.returncode == 0 and passed:
                finish_basis()
            status = "PASS" if (proc.returncode == 0 and passed) else "FAIL"
            msg = "" if status == "PASS" else f"rc={proc.returncode} passed={passed} stderr={err_txt[-300:]}"
            state.update(
                status=status,
                returncode=proc.returncode,
                elapsed_s=round(elapsed, 2),
                queued_s=round((state["started_epoch"] or queued_epoch) - queued_epoch, 2),
                finished_epoch=time.time(),
                message=msg,
            )
        except Exception as exc:
            elapsed = time.monotonic() - t0
            state.update(
                status="FAIL",
                returncode=None,
                elapsed_s=round(elapsed, 2),
                queued_s=round((state["started_epoch"] or queued_epoch) - queued_epoch, 2),
                finished_epoch=time.time(),
                message=str(exc),
            )
        finally:
            shutil.rmtree(sdir, ignore_errors=True)

        _atomic_write_json(state_file, state)
        return state


    def main() -> int:
        ap = argparse.ArgumentParser()
        ap.add_argument("--manifest", help="Batch manifest JSON; required unless --compact-op4 is used")
        ap.add_argument(
            "--compact-op4",
            nargs=4,
            metavar=("INPUT", "OUTPUT", "NUM_MODES", "N_CTRL"),
            help="Compact one OP4 in this process and exit",
        )
        args = ap.parse_args()
        if args.compact_op4:
            if args.manifest:
                ap.error("--manifest and --compact-op4 are mutually exclusive")
            source, output, modes, controls = args.compact_op4
            modes, controls = int(modes), int(controls)
            if modes < 1 or controls < 1:
                ap.error("NUM_MODES and N_CTRL must be positive")
            compact_native_basis_op4(source, output, num_modes=modes, n_ctrl=controls)
            if not compact_valid(Path(output), modes, controls):
                raise ValueError("Compact native basis validation failed")
            return 0
        if not args.manifest:
            ap.error("--manifest is required for batch execution")

        manifest_path = Path(args.manifest).resolve()
        batch_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        settings = manifest["settings"]
        workers = int(settings["workers"])
        smp = int(settings["smp"])
        memory = str(settings["memory"])
        timeout = int(settings["timeout_seconds"])
        nastran_bin = str(settings["nastran_bin"])
        batch_name = str(manifest["batch_name"])

        if workers < 1 or smp < 1 or workers * smp > MAX_THREADS or workers > MAX_LICENSES:
            raise SystemExit(
                f"Node {NODE} budget exceeded: workers={workers}, smp={smp}, "
                f"max_threads={MAX_THREADS}, max_licenses={MAX_LICENSES}"
            )
        if smp > 1 and MAX_TOKENS is not None and workers * smp > MAX_TOKENS:
            raise SystemExit(f"Node {NODE} parallel token budget exceeded: {workers}*{smp} > {MAX_TOKENS}")

        jobs = manifest["jobs"]
        scratch = SCRATCH_ROOT / f"{batch_name}_{NODE}"
        scratch.mkdir(parents=True, exist_ok=True)
        status_path = batch_dir / f"batch_status_{NODE}.json"
        results = {}
        started = time.time()

        def dump_state(state_name: str) -> None:
            counts = {}
            for r in results.values():
                counts[r["status"]] = counts.get(r["status"], 0) + 1
            payload = {
                "state": state_name,
                "node": NODE,
                "batch_name": batch_name,
                "pid": os.getpid(),
                "total": len(jobs),
                "done": len(results),
                "counts": counts,
                "workers": workers,
                "smp": smp,
                "elapsed_wall_s": round(time.time() - started, 1),
                "results": list(results.values()),
            }
            _atomic_write_json(status_path, payload)

        dump_state("RUNNING")
        stages = sorted({int(j.get("stage", 0)) for j in jobs})
        for st in stages:
            stage_jobs = [j for j in jobs if int(j.get("stage", 0)) == st]
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {
                    pool.submit(run_one, j, batch_dir, nastran_bin, scratch, smp, memory, timeout): j
                    for j in stage_jobs
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    res = fut.result()
                    results[res["id"]] = res
                    print(
                        f"[{NODE} {len(results)}/{len(jobs)}] {res['id']}: {res['status']} "
                        f"({res['elapsed_s']}s) {res.get('message', '')}",
                        flush=True,
                    )
                    dump_state("RUNNING")

        shutil.rmtree(scratch, ignore_errors=True)
        final_state = (
            "COMPLETED"
            if all(r["status"] in ("PASS", "REUSED_PASS") for r in results.values())
            else "COMPLETED_WITH_FAILURES"
        )
        dump_state(final_state)
        print(f"BATCH_DONE node={NODE} state={final_state} total={len(jobs)}", flush=True)
        return 0 if final_state == "COMPLETED" else 1


    if __name__ == "__main__":
        raise SystemExit(main())
    '''
)


def render_ch4_remote_worker(
    node: str,
    *,
    spec: Mapping[str, Any] | None = None,
    path: str | Path | None = None,
) -> str:
    """Render the standalone Ch4 v2 detached remote worker script for node 3389 or 6002."""
    resolved_spec = dict(get_ch4_node_spec(node, path=path) if spec is None else spec)
    max_threads = effective_max_threads(resolved_spec)
    max_tokens = effective_max_parallel_tokens(resolved_spec, default=DEFAULT_MAX_PARALLEL_TOKENS)
    max_licenses = int(resolved_spec.get("max_licenses") or resolved_spec.get("max_workers") or 32)
    env_script = resolved_spec.get("env_script") or ""
    body = (
        _REMOTE_WORKER_BODY.replace("__NODE_REPR__", repr(str(node)))
        .replace("__REMOTE_ROOT_REPR__", repr(str(resolved_spec["remote_root"])))
        .replace("__SCRATCH_ROOT_REPR__", repr(str(resolved_spec["remote_scratch_root"])))
        .replace("__MAX_THREADS__", str(int(max_threads)))
        .replace("__MAX_TOKENS__", repr(max_tokens))
        .replace("__MAX_LICENSES__", str(int(max_licenses)))
        .replace("__ENV_SCRIPT_REPR__", repr(str(env_script)))
    )
    return (
        "from __future__ import annotations\n\n"
        + inspect.getsource(read_op4_numpy)
        + "\n\n"
        + inspect.getsource(compact_native_basis_op4)
        + "\n\n"
        + body
    )


class Ch4NodeClient(ClusterNodeClient):
    """Context-managed SSH/SFTP client scoped to node 3389 or 6002 ch4_v2 remote root."""

    def __init__(
        self,
        node: str,
        *,
        password: str | None = None,
        password_env: tuple[str, ...] | str = DEFAULT_PASSWORD_ENVS,
        host_key_policy: str | None = None,
        timeout: int = 30,
        keepalive: int = 30,
        local_output_guard: Callable[[Path], Path] | None = ch4_v2_output_path,
        path: str | Path | None = None,
    ) -> None:
        spec = get_ch4_node_spec(node, path=path)
        super().__init__(
            spec,
            remote_root=spec["remote_root"],
            password=password,
            password_env=password_env,
            host_key_policy=host_key_policy,
            timeout=timeout,
            keepalive=keepalive,
            local_output_guard=local_output_guard,
            path=path,
        )
        self.node = str(node)
        self.spec = spec


def _assert_no_active_jobs(client: Ch4NodeClient, batch_name: str, jobs: list[dict[str, Any]]) -> None:
    """Single-roundtrip remote probe rejecting overwrite of jobs with a live QUEUED/RUNNING worker PID."""
    batch_abs = client.remote_path(batch_name)
    python_bin = str(client.spec["python_bin"])
    probe_script = "\n".join(
        [
            "import json, os",
            "from pathlib import Path",
            "root = Path.cwd()",
            "def alive(pid):",
            "    if not isinstance(pid, int) or pid <= 0:",
            "        return False",
            "    if os.name == 'posix':",
            "        if Path('/proc').is_dir():",
            "            return Path(f'/proc/{pid}').exists()",
            "        try:",
            "            os.kill(pid, 0)",
            "            return True",
            "        except OSError:",
            "            return False",
            "    return pid == os.getpid()",
            "active = []",
            "for p in root.rglob('solver_state.json'):",
            "    try:",
            "        rec = json.loads(p.read_text(encoding='utf-8'))",
            "    except (OSError, ValueError):",
            "        continue",
            "    if rec.get('status') in ('QUEUED', 'RUNNING') and alive(rec.get('pid')):",
            "        active.append({'rel_dir': p.parent.relative_to(root).as_posix(), 'status': rec.get('status'), 'pid': rec.get('pid')})",
            "print(json.dumps(active))",
        ]
    )
    cmd = (
        f"if [ -d {shlex.quote(batch_abs)} ]; then "
        f"cd {shlex.quote(batch_abs)} && {shlex.quote(python_bin)} -c {shlex.quote(probe_script)}; "
        f"else echo '[]'; fi"
    )
    raw = client.command(cmd).strip()
    entries = json.loads(raw.splitlines()[-1]) if raw else []
    active_by_rel = {str(e["rel_dir"]): e for e in entries}
    for job in jobs:
        rel_dir = job["rel_dir"]
        if rel_dir in active_by_rel:
            info = active_by_rel[rel_dir]
            raise ValueError(
                f"[{client.node}] Refusing to overwrite active job {job['id']} "
                f"({batch_name}/{rel_dir}: {info['status']}, pid={info['pid']})"
            )


def _upload_shard_bundle(
    client: Ch4NodeClient,
    local_batch_dir: Path,
    batch_name: str,
    jobs: list[dict[str, Any]],
) -> int:
    files = collect_job_closure(local_batch_dir, jobs)
    remote_dir = client.remote_path(batch_name)
    client.command("mkdir -p " + shlex.quote(remote_dir))
    tar_rel = posixpath.join(batch_name, f"_upload_{client.node}.tar.gz")
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        local_tar = Path(tmp.name)
    try:
        with tarfile.open(local_tar, "w:gz", compresslevel=3) as tf:
            for src in files:
                tf.add(src, arcname=src.relative_to(local_batch_dir).as_posix())
        client.upload(local_tar, tar_rel)
    finally:
        local_tar.unlink(missing_ok=True)
    tar_abs = client.remote_path(tar_rel)
    client.command(
        f"cd {shlex.quote(remote_dir)} && tar -xzf {shlex.quote(tar_abs)} && rm -f {shlex.quote(tar_abs)}",
        timeout=600,
    )
    return len(files)


def submit_node_batch(
    node: str,
    local_batch_dir: str | Path,
    batch_name: str,
    jobs: Iterable[Mapping[str, Any]],
    *,
    run: bool = False,
    smp: int = 1,
    max_workers: int | None = None,
    memory: str = "10gb",
    timeout_seconds: int = 1800,
    compact_op4: bool = True,
    skip_upload: bool = False,
    password: str | None = None,
    host_key_policy: str | None = None,
    local_output_guard: Callable[[Path], Path] | None = ch4_v2_output_path,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Upload shard inputs and launch a detached nohup Ch4 v2 worker pool on one node."""
    _require(bool(run), "Remote Nastran submission requires explicit run=True.")
    validated = validate_ch4_jobs(batch_name, jobs, default_compact_op4=compact_op4)
    job_list = validated["jobs"]
    _require(bool(job_list), f"At least one job is required for node {node} submission.")

    local_dir = Path(local_batch_dir).resolve()
    if local_output_guard is not None:
        local_dir = local_output_guard(local_dir)
    budget = validate_ch4_node_budget(node, len(job_list), smp, max_workers=max_workers, path=path)
    spec = get_ch4_node_spec(node, path=path)

    manifest = {
        "batch_name": batch_name,
        "node": str(node),
        "jobs": job_list,
        "settings": {
            "workers": budget["workers"],
            "smp": budget["smp"],
            "memory": str(memory),
            "nastran_bin": str(spec["nastran_bin"]),
            "timeout_seconds": int(timeout_seconds),
        },
    }
    manifest_rel = posixpath.join(batch_name, f"manifest_{node}.json")
    worker_rel = posixpath.join(batch_name, f"ch4_dual_worker_{node}.py")
    status_rel = posixpath.join(batch_name, f"batch_status_{node}.json")
    log_rel = posixpath.join(batch_name, f"batch_{node}.log")

    with Ch4NodeClient(
        node,
        password=password,
        host_key_policy=host_key_policy,
        local_output_guard=local_output_guard,
        path=path,
    ) as client:
        _assert_no_active_jobs(client, batch_name, job_list)
        uploaded_files = 0 if skip_upload else _upload_shard_bundle(client, local_dir, batch_name, job_list)
        client.upload_text(render_ch4_remote_worker(node, spec=spec), worker_rel)
        client.upload_text(json.dumps(manifest, indent=2) + "\n", manifest_rel)
        worker_abs = client.remote_path(worker_rel)
        manifest_abs = client.remote_path(manifest_rel)
        log_abs = client.remote_path(log_rel)
        batch_abs = client.remote_path(batch_name)
        python_bin = str(spec["python_bin"])
        cmd = (
            f"cd {shlex.quote(batch_abs)} || exit 1; "
            f"nohup {shlex.quote(python_bin)} -u -B {shlex.quote(worker_abs)} "
            f"--manifest {shlex.quote(manifest_abs)} > {shlex.quote(log_abs)} 2>&1 < /dev/null & "
            f"pid=$!; echo $pid"
        )
        pid = int(client.command(cmd).strip().splitlines()[-1])

    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / f"manifest_{node}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "SUBMITTED",
        "node": str(node),
        "pid": pid,
        "batch_name": batch_name,
        "remote_dir": posixpath.join(spec["remote_root"], batch_name),
        "manifest_rel": manifest_rel,
        "status_rel": status_rel,
        "log_rel": log_rel,
        "uploaded_files": uploaded_files,
        "job_count": len(job_list),
        "job_ids": [j["id"] for j in job_list],
        "budget": budget,
    }


def submit_dual_node_batch(
    local_batch_dir: str | Path,
    batch_name: str,
    jobs: Iterable[Mapping[str, Any]] | None = None,
    *,
    sharded_jobs: Mapping[str, Iterable[Mapping[str, Any]]] | None = None,
    nodes: Iterable[str] = CH4_DUAL_NODES,
    run: bool = False,
    smp: int | Mapping[str, int] = 1,
    max_workers_by_node: Mapping[str, int] | None = None,
    weights: Mapping[str, float] | None = None,
    group_key: Callable[[dict[str, Any]], str] | None = None,
    memory: str = "10gb",
    timeout_seconds: int = 1800,
    compact_op4: bool = True,
    skip_upload: bool = False,
    password: str | None = None,
    host_key_policy: str | None = None,
    local_output_guard: Callable[[Path], Path] | None = ch4_v2_output_path,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Shard jobs across 3389 + 6002 (or submit an explicit shard map) using detached nohup workers."""
    _require(bool(run), "Remote Nastran submission requires explicit run=True.")
    _require((jobs is None) != (sharded_jobs is None), "Specify exactly one of jobs or sharded_jobs.")
    if sharded_jobs is None:
        validated = validate_ch4_jobs(batch_name, jobs or [], default_compact_op4=compact_op4)
        shard_map = shard_jobs_across_nodes(
            validated["jobs"],
            nodes=nodes,
            smp=smp,
            max_workers_by_node=max_workers_by_node,
            weights=weights,
            group_key=group_key,
            path=path,
        )
    else:
        shard_map = {}
        seen_ids: set[str] = set()
        seen_dirs: set[str] = set()
        for n, n_jobs in sharded_jobs.items():
            v = validate_ch4_jobs(batch_name, n_jobs, default_compact_op4=compact_op4)["jobs"]
            for j in v:
                _require(j["id"] not in seen_ids, f"Duplicate job id across shards: {j['id']}")
                _require(j["rel_dir"] not in seen_dirs, f"Duplicate job rel_dir across shards: {j['rel_dir']}")
                seen_ids.add(j["id"])
                seen_dirs.add(j["rel_dir"])
            shard_map[str(n)] = v

    active_nodes = [n for n, n_jobs in shard_map.items() if n_jobs]
    _require(bool(active_nodes), "No jobs to submit across nodes.")

    # Resolve password once before fanning out across threads.
    secret = password if password is not None else get_ssh_password()

    def _submit_one(node_id: str) -> tuple[str, dict[str, Any]]:
        node_smp = int(smp[node_id]) if isinstance(smp, Mapping) else int(smp)
        mw = max_workers_by_node.get(node_id) if max_workers_by_node is not None else None
        rec = submit_node_batch(
            node_id,
            local_batch_dir,
            batch_name,
            shard_map[node_id],
            run=True,
            smp=node_smp,
            max_workers=mw,
            memory=memory,
            timeout_seconds=timeout_seconds,
            compact_op4=compact_op4,
            skip_upload=skip_upload,
            password=secret,
            host_key_policy=host_key_policy,
            local_output_guard=local_output_guard,
            path=path,
        )
        return node_id, rec

    receipts: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_nodes)) as pool:
        futs = [pool.submit(_submit_one, n) for n in active_nodes]
        for fut in concurrent.futures.as_completed(futs):
            n, rec = fut.result()
            receipts[n] = rec

    ordered_receipts = {n: receipts[n] for n in active_nodes}
    return {
        "status": "SUBMITTED",
        "batch_name": batch_name,
        "total_jobs": sum(r["job_count"] for r in ordered_receipts.values()),
        "shards": ordered_receipts,
    }


def poll_node_batch(
    node: str,
    batch_name: str,
    *,
    pid: int | None = None,
    password: str | None = None,
    host_key_policy: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Read batch_status_<node>.json and verify whether the detached remote worker PID is alive."""
    status_rel = posixpath.join(batch_name, f"batch_status_{node}.json")
    with Ch4NodeClient(node, password=password, host_key_policy=host_key_policy, path=path) as client:
        try:
            payload = client.read_json(status_rel)
        except FileNotFoundError:
            payload = {"state": "STARTING", "node": str(node), "batch_name": batch_name, "done": 0, "total": 0}
        check_pid = pid if pid is not None else payload.get("pid")
        alive = False
        if isinstance(check_pid, int) and check_pid > 0:
            out = client.command(f"if kill -0 {check_pid} 2>/dev/null; then echo ALIVE; else echo DEAD; fi").strip()
            alive = out.endswith("ALIVE")
        state = str(payload.get("state", "UNKNOWN"))
        if state in ("STARTING", "RUNNING") and check_pid is not None and not alive:
            # Re-read once after observing DEAD to avoid a TOCTOU race when the worker just completed and exited.
            try:
                payload = client.read_json(status_rel)
            except FileNotFoundError:
                pass
            state = str(payload.get("state", "UNKNOWN"))
            if state in ("STARTING", "RUNNING"):
                state = "DEAD_INCOMPLETE"
    return {**payload, "node": str(node), "state": state, "pid": check_pid, "pid_alive": alive}


def poll_dual_node_batch(
    submission: Mapping[str, Any],
    *,
    password: str | None = None,
    host_key_policy: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Poll status for every node shard in a dual-node submission receipt."""
    batch_name = str(submission["batch_name"])
    shards = submission["shards"]
    secret = password if password is not None else get_ssh_password()
    per_node: dict[str, dict[str, Any]] = {}
    for node_id, rec in shards.items():
        per_node[str(node_id)] = poll_node_batch(
            str(node_id),
            batch_name,
            pid=rec.get("pid"),
            password=secret,
            host_key_policy=host_key_policy,
            path=path,
        )
    terminal = {"COMPLETED", "COMPLETED_WITH_FAILURES", "DEAD_INCOMPLETE"}
    all_done = all(v["state"] in terminal for v in per_node.values())
    if not all_done:
        agg_state = "RUNNING"
    elif all(v["state"] == "COMPLETED" for v in per_node.values()):
        agg_state = "COMPLETED"
    else:
        agg_state = "COMPLETED_WITH_FAILURES"
    return {
        "batch_name": batch_name,
        "state": agg_state,
        "all_done": all_done,
        "done": sum(int(v.get("done", 0)) for v in per_node.values()),
        "total": sum(int(v.get("total", 0)) for v in per_node.values()),
        "nodes": per_node,
    }


def wait_dual_node_batch(
    submission: Mapping[str, Any],
    *,
    poll_interval_s: float = 15.0,
    batch_timeout: float = 7200.0,
    password: str | None = None,
    host_key_policy: str | None = None,
    path: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Block until all shards in a dual-node submission finish or batch_timeout expires."""
    secret = password if password is not None else get_ssh_password()
    deadline = time.monotonic() + float(batch_timeout)
    while True:
        snap = poll_dual_node_batch(
            submission,
            password=secret,
            host_key_policy=host_key_policy,
            path=path,
        )
        if progress_callback is not None:
            progress_callback(snap)
        if snap["all_done"]:
            return snap
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Dual-node batch {submission['batch_name']!r} did not complete within {batch_timeout}s "
                f"(done={snap['done']}/{snap['total']})."
            )
        time.sleep(max(0.1, float(poll_interval_s)))


def _safe_extract_tar(
    tar_path: Path,
    local_dir: Path,
    local_output_guard: Callable[[Path], Path] | None,
) -> int:
    root = local_dir.resolve()
    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            _require(not (member.issym() or member.islnk()), f"Refusing symlink/hardlink in remote tar: {member.name}")
            if not member.isfile():
                continue
            rel = PurePosixPath(member.name)
            _require(
                not rel.is_absolute() and ".." not in rel.parts and bool(rel.parts),
                f"Unsafe member path in remote tar: {member.name!r}",
            )
            dst = (root.joinpath(*rel.parts)).resolve()
            _require(root in dst.parents, f"Tar member escaped {root}: {member.name}")
            if local_output_guard is not None:
                local_output_guard(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src_stream = tf.extractfile(member)
            _require(src_stream is not None, f"Failed to read tar member: {member.name}")
            tmp = dst.with_name(dst.name + ".extract")
            try:
                with src_stream, tmp.open("wb") as out_stream:
                    out_stream.write(src_stream.read())
                tmp.replace(dst)
            finally:
                tmp.unlink(missing_ok=True)
            extracted += 1
    return extracted


def fetch_node_results(
    node: str,
    local_batch_dir: str | Path,
    batch_name: str,
    *,
    download_op2: bool = True,
    download_patterns: Iterable[str] | None = None,
    compact_op4: bool = True,
    password: str | None = None,
    host_key_policy: str | None = None,
    local_output_guard: Callable[[Path], Path] | None = ch4_v2_output_path,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Pack and download finished shard results from one compute node into local_batch_dir."""
    local_dir = Path(local_batch_dir).resolve()
    if local_output_guard is not None:
        local_dir = local_output_guard(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    patterns = (
        list(download_patterns)
        if download_patterns is not None
        else list(_DEFAULT_DOWNLOAD_PATTERNS)
    )
    if download_patterns is None:
        if not compact_op4:
            patterns.append("native_basis.op4")
        if download_op2:
            patterns.append("*.op2")

    spec = get_ch4_node_spec(node, path=path)
    tar_name = f"_results_{node}.tar.gz"
    tar_rel = posixpath.join(batch_name, tar_name)
    pack_script = "\n".join(
        [
            "import fnmatch, json, tarfile",
            "from pathlib import Path",
            "root = Path.cwd()",
            f"manifest = json.loads((root / 'manifest_{node}.json').read_text(encoding='utf-8'))",
            f"patterns = {json.dumps(patterns)}",
            "rel_dirs = sorted({j['rel_dir'] for j in manifest['jobs']})",
            f"out = root / {tar_name!r}",
            "tmp = out.with_name(out.name + '.tmp')",
            "count = 0",
            "with tarfile.open(tmp, 'w:gz', compresslevel=3) as tf:",
            f"    for top in ('batch_status_{node}.json', 'batch_{node}.log'):",
            "        p = root / top",
            "        if p.is_file():",
            "            tf.add(p, arcname=top)",
            "            count += 1",
            "    for rd in rel_dirs:",
            "        d = root / rd",
            "        if not d.is_dir():",
            "            continue",
            "        for f in sorted(d.iterdir()):",
            "            if f.is_file() and any(fnmatch.fnmatch(f.name, pat) for pat in patterns):",
            "                tf.add(f, arcname=f.relative_to(root).as_posix())",
            "                count += 1",
            "tmp.replace(out)",
            "print(count)",
        ]
    )

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp_f:
        local_tar = Path(tmp_f.name)
    try:
        with Ch4NodeClient(
            node,
            password=password,
            host_key_policy=host_key_policy,
            local_output_guard=None,
            path=path,
        ) as client:
            batch_abs = client.remote_path(batch_name)
            python_bin = str(spec["python_bin"])
            packed_out = client.command(
                f"cd {shlex.quote(batch_abs)} && {shlex.quote(python_bin)} -c {shlex.quote(pack_script)}",
                timeout=600,
            )
            packed_count = int(packed_out.strip().splitlines()[-1])
            client.download(tar_rel, local_tar)
            tar_abs = client.remote_path(tar_rel)
            client.command("rm -f " + shlex.quote(tar_abs))
        extracted = _safe_extract_tar(local_tar, local_dir, local_output_guard)
    finally:
        local_tar.unlink(missing_ok=True)

    status_file = local_dir / f"batch_status_{node}.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else {}
    return {
        "node": str(node),
        "packed_files": packed_count,
        "extracted_files": extracted,
        "status": status,
    }


def fetch_dual_node_results(
    submission: Mapping[str, Any],
    local_batch_dir: str | Path,
    *,
    download_op2: bool = True,
    download_patterns: Iterable[str] | None = None,
    compact_op4: bool = True,
    password: str | None = None,
    host_key_policy: str | None = None,
    local_output_guard: Callable[[Path], Path] | None = ch4_v2_output_path,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Fetch results from all shards in a dual-node submission and write merged batch_status.json."""
    batch_name = str(submission["batch_name"])
    shards = submission["shards"]
    secret = password if password is not None else get_ssh_password()
    local_dir = Path(local_batch_dir).resolve()
    if local_output_guard is not None:
        local_dir = local_output_guard(local_dir)

    per_node: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(shards))) as pool:
        futs = {
            pool.submit(
                fetch_node_results,
                str(n),
                local_dir,
                batch_name,
                download_op2=download_op2,
                download_patterns=download_patterns,
                compact_op4=compact_op4,
                password=secret,
                host_key_policy=host_key_policy,
                local_output_guard=local_output_guard,
                path=path,
            ): str(n)
            for n in shards
        }
        for fut in concurrent.futures.as_completed(futs):
            n = futs[fut]
            per_node[n] = fut.result()

    all_results: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for n in shards:
        st = per_node[str(n)]["status"]
        for r in st.get("results", []):
            all_results.append(r)
            counts[r["status"]] = counts.get(r["status"], 0) + 1
    total_expected = int(submission.get("total_jobs", len(all_results)))
    all_passed = (
        len(all_results) == total_expected
        and all(r.get("status") in ("PASS", "REUSED_PASS") for r in all_results)
        and all(per_node[str(n)]["status"].get("state") == "COMPLETED" for n in shards)
    )
    merged = {
        "batch_name": batch_name,
        "state": "COMPLETED" if all_passed else "COMPLETED_WITH_FAILURES",
        "total": total_expected,
        "done": len(all_results),
        "counts": counts,
        "nodes": {str(n): per_node[str(n)]["status"].get("state", "UNKNOWN") for n in shards},
        "results": all_results,
    }
    (local_dir / "batch_status.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return {"downloads": per_node, "status": merged}


def run_dual_node_batch(
    local_batch_dir: str | Path,
    batch_name: str,
    jobs: Iterable[Mapping[str, Any]],
    *,
    nodes: Iterable[str] = CH4_DUAL_NODES,
    run: bool = False,
    smp: int | Mapping[str, int] = 1,
    max_workers_by_node: Mapping[str, int] | None = None,
    weights: Mapping[str, float] | None = None,
    group_key: Callable[[dict[str, Any]], str] | None = None,
    memory: str = "10gb",
    timeout_seconds: int = 1800,
    compact_op4: bool = True,
    download_op2: bool = True,
    download_patterns: Iterable[str] | None = None,
    poll_interval_s: float = 15.0,
    batch_timeout: float = 7200.0,
    skip_upload: bool = False,
    password: str | None = None,
    host_key_policy: str | None = None,
    local_output_guard: Callable[[Path], Path] | None = ch4_v2_output_path,
    path: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """End-to-end dual-node Ch4 v2 batch helper: submit via nohup -> poll -> fetch."""
    _require(bool(run), "Remote Nastran execution requires explicit run=True.")
    secret = password if password is not None else get_ssh_password()
    submission = submit_dual_node_batch(
        local_batch_dir,
        batch_name,
        jobs,
        nodes=nodes,
        run=True,
        smp=smp,
        max_workers_by_node=max_workers_by_node,
        weights=weights,
        group_key=group_key,
        memory=memory,
        timeout_seconds=timeout_seconds,
        compact_op4=compact_op4,
        skip_upload=skip_upload,
        password=secret,
        host_key_policy=host_key_policy,
        local_output_guard=local_output_guard,
        path=path,
    )
    wait_state = wait_dual_node_batch(
        submission,
        poll_interval_s=poll_interval_s,
        batch_timeout=batch_timeout,
        password=secret,
        host_key_policy=host_key_policy,
        path=path,
        progress_callback=progress_callback,
    )
    fetched = fetch_dual_node_results(
        submission,
        local_batch_dir,
        download_op2=download_op2,
        download_patterns=download_patterns,
        compact_op4=compact_op4,
        password=secret,
        host_key_policy=host_key_policy,
        local_output_guard=local_output_guard,
        path=path,
    )
    return {
        "submission": submission,
        "poll": wait_state,
        "downloads": fetched["downloads"],
        "status": fetched["status"],
    }
