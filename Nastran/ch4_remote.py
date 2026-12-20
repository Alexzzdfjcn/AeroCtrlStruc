"""Remote Linux MSC Nastran 72-thread batch uploader, parallel pool runner, and selective result fetcher.

Runs paramiko through D:/anaconda3/python.exe when invoked from pyNastran env so zero extra packages are required.
"""

from __future__ import annotations

import json
import os
import posixpath
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from Nastran.ch4_config import REMOTE_SERVER, get_ssh_password
from Nastran.ch4_aero_static import read_op4_numpy, compact_native_basis_op4
from Nastran.rt_common.cluster import validate_node_budget
import inspect

# Server-side Python worker pool script uploaded into each remote batch directory
REMOTE_POOL_SCRIPT = textwrap.dedent(
    '''\
    """Parallel MSC Nastran batch executor on Linux server (respects max_workers * smp <= 72)."""
    import argparse
    import concurrent.futures
    import json
    import os
    import re
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    def compact_valid(path, num_modes=36, n_ctrl=3):
        import numpy as np
        try:
            with np.load(path, allow_pickle=False) as d:
                n = num_modes + n_ctrl
                return (d["MHH"].shape == (n,n) and d["KHH"].shape == (n,n) and
                        d["EPHI"].shape == (n_ctrl,n) and d["erows"].shape == (n_ctrl,) and
                        d["phdh_sample"].shape == (len(d["sample_idx"]),num_modes) and
                        np.linalg.matrix_rank(d["EPHI"][:,num_modes:]) == n_ctrl and
                        all(np.isfinite(d[k]).all() for k in d.files))
        except (OSError, ValueError, KeyError):
            return False

    def job_passed(job_dir: Path, stem: str, required_exts: list[str], compact_op4=True, num_modes=36) -> bool:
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

    def run_one(job: dict, batch_dir: Path, nastran_bin: str, scratch_root: Path, smp: int, memory: str, timeout: int) -> dict:
        jdir = batch_dir / job["rel_dir"]
        bdf = job["bdf"]
        stem = Path(bdf).stem
        req = job.get("required_outputs", [".op2"])
        compact = job.get("compact_op4", True)
        num_modes = int(job.get("num_modes", 36))
        def finish_basis():
            native = jdir / "native_basis.op4"
            if compact and native.is_file():
                out = jdir / "native_basis_compact.npz"
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--compact-op4",
                                str(native), str(out), str(num_modes), "3"], check=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if not compact_valid(out, num_modes):
                    raise ValueError("Compact native basis validation failed")
                native.unlink()
        if job_passed(jdir, stem, req, compact, num_modes):
            try:
                finish_basis()
            except Exception as exc:
                return {"id": job["id"], "status": "FAIL", "elapsed_s": 0.0, "message": str(exc)}
            return {"id": job["id"], "status": "REUSED_PASS", "elapsed_s": 0.0}

        sdir = scratch_root / job["id"]
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)
        sdir.mkdir(parents=True, exist_ok=True)

        # Clean stale outputs for this stem only
        for ext in (".f06", ".f04", ".log", ".op2", ".xdb", ".DBALL", ".MASTER", ".plt", ".pch"):
            p = jdir / f"{stem}{ext}"
            if p.is_file():
                p.unlink()
        (jdir / "native_basis_compact.npz").unlink(missing_ok=True)
        for f in jdir.glob("*.op4"):
            f.unlink()

        cmd = [
            nastran_bin,
            bdf,
            f"out={stem}",
            "batch=no",
            "scr=yes",
            f"sdir={sdir}",
            f"memory={memory}",
            f"smp={smp}",
        ]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(jdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            elapsed = time.monotonic() - t0
            passed = job_passed(jdir, stem, req, compact, num_modes)
            if proc.returncode == 0 and passed:
                finish_basis()
            status = "PASS" if (proc.returncode == 0 and passed) else "FAIL"
            msg = "" if status == "PASS" else f"rc={proc.returncode} passed={passed} stderr={proc.stderr[-300:]}"
        except (ValueError, OSError) as exc:
            elapsed = time.monotonic() - t0
            status, msg = "FAIL", str(exc)
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - t0
            status = "TIMEOUT"
            msg = f"Timed out after {timeout}s"
        except Exception as exc:
            elapsed = time.monotonic() - t0
            status, msg = "FAIL", str(exc)
        finally:
            shutil.rmtree(sdir, ignore_errors=True)

        return {"id": job["id"], "status": status, "elapsed_s": round(elapsed, 2), "message": msg}

    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("--manifest", help="Batch manifest JSON; required unless --compact-op4 is used")
        ap.add_argument("--compact-op4", nargs=4, metavar=("INPUT", "OUTPUT", "NUM_MODES", "N_CTRL"),
                        help="Compact one OP4 in this process and exit; paths relative to cwd, modes/controls positive integers")
        ap.add_argument("--workers", type=int, default=24)
        ap.add_argument("--smp", type=int, default=1)
        ap.add_argument("--memory", default="10gb")
        ap.add_argument("--timeout", type=int, default=1800)
        ap.add_argument("--nastran-bin", default="/opt/MSC.Software/MSC_Nastran/2024.2/bin/nast20242")
        ap.add_argument("--scratch-root", default="/tmp/panx_ch4_rt_scratch")
        args = ap.parse_args()
        if args.compact_op4:
            if args.manifest:
                ap.error("--manifest and --compact-op4 are mutually exclusive")
            source, output, modes, controls = args.compact_op4
            modes, controls = int(modes), int(controls)
            if modes < 1 or controls < 1:
                ap.error("NUM_MODES and N_CTRL must be positive")
            compact_native_basis_op4(source, output, num_modes=modes, n_ctrl=controls)
            if not compact_valid(output, modes, controls):
                raise ValueError("Compact native basis validation failed")
            return
        if not args.manifest:
            ap.error("--manifest is required for batch execution")
        if args.workers < 1 or args.smp < 1 or args.workers * args.smp > 72 or args.workers > 32:
            raise SystemExit(f"Thread budget exceeded: {args.workers}*{args.smp} > 72")

        manifest_path = Path(args.manifest).resolve()
        batch_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        jobs = manifest["jobs"]
        scratch = Path(args.scratch_root) / batch_dir.name
        scratch.mkdir(parents=True, exist_ok=True)

        status_path = batch_dir / "batch_status.json"
        results = {}
        if status_path.is_file():
            previous = json.loads(status_path.read_text(encoding="utf-8"))
            results = {r["id"]: r for r in previous.get("results", []) if r["id"] in {j["id"] for j in jobs}}
        started = time.time()

        def dump_state(state_name: str):
            counts = {}
            for r in results.values():
                counts[r["status"]] = counts.get(r["status"], 0) + 1
            payload = {
                "state": state_name,
                "total": len(jobs),
                "done": len(results),
                "counts": counts,
                "workers": args.workers,
                "smp": args.smp,
                "elapsed_wall_s": round(time.time() - started, 1),
                "results": list(results.values()),
            }
            status_path.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")

        dump_state("RUNNING")
        # Group by stage so dependent jobs (e.g. stage 0 SOL103 -> stage 1 SOL145/SOL101) execute in order
        stages = sorted({int(j.get("stage", 0)) for j in jobs})
        for st in stages:
            stage_jobs = [j for j in jobs if int(j.get("stage", 0)) == st]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                fut_map = {
                    pool.submit(run_one, j, batch_dir, args.nastran_bin, scratch, args.smp, args.memory, args.timeout): j
                    for j in stage_jobs
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    res = fut.result()
                    results[res["id"]] = res
                    print(f"[{len(results)}/{len(jobs)}] {res['id']}: {res['status']} ({res['elapsed_s']}s) {res.get('message', '')}", flush=True)
                    dump_state("RUNNING")

        shutil.rmtree(scratch, ignore_errors=True)
        final_state = "COMPLETED" if all(r["status"] in ("PASS", "REUSED_PASS") for r in results.values()) else "COMPLETED_WITH_FAILURES"
        dump_state(final_state)
        print(f"BATCH_DONE state={final_state} total={len(jobs)}", flush=True)

    if __name__ == "__main__":
        main()
    '''
)


REMOTE_POOL_SCRIPT = "from __future__ import annotations\n" + inspect.getsource(read_op4_numpy) + "\n" + inspect.getsource(compact_native_basis_op4) + "\n" + REMOTE_POOL_SCRIPT


def validate_thread_budget(workers: int, smp: int) -> None:
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (workers, smp)) or workers <= 0 or smp <= 0:
        raise ValueError(f"workers={workers} and smp={smp} must be positive.")
    spec = {**REMOTE_SERVER, "max_workers": REMOTE_SERVER["max_licenses"]}
    plan = validate_node_budget(spec, workers, smp, max_licenses=REMOTE_SERVER["max_licenses"])
    if plan["workers"] != workers:
        raise ValueError(
            f"Requested {workers}*{smp}={workers*smp} exceeds "
            f"{REMOTE_SERVER['max_licenses']}-license / {REMOTE_SERVER['max_total_threads']}-thread ceiling."
        )


def build_batch_manifest(batch_name: str, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate and wrap remote batch job manifest."""
    if not batch_name or batch_name in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-." for c in batch_name):
        raise ValueError("Unsafe batch name")
    seen = set()
    cleaned = []
    for j in jobs:
        jid = str(j["id"])
        if jid in seen:
            raise ValueError(f"Duplicate job id in manifest: {jid}")
        for key in ("rel_dir", "bdf"):
            value = str(j[key]).replace("\\", "/")
            if not value or value.startswith("/") or ":" in value or ".." in value.split("/"):
                raise ValueError(f"Unsafe job {key}: {value}")
        outputs = list(j.get("required_outputs", [".op2"]))
        if any(not isinstance(ext, str) or not ext or "/" in ext or "\\" in ext or ext in (".", "..") for ext in outputs):
            raise ValueError("Unsafe required output name")
        if not str(j["bdf"]).lower().endswith(".bdf") or "/" in str(j["bdf"]).replace("\\", "/"):
            raise ValueError("Job BDF must be a local .bdf basename")
        if int(j.get("num_modes",36)) < 7:
            raise ValueError("num_modes must include six rigid and at least one elastic mode")
        if not jid or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-." for c in jid) or jid in (".", ".."):
            raise ValueError("Unsafe job id")
        seen.add(jid)
        cleaned.append(
            {
                "id": jid,
                "rel_dir": str(j["rel_dir"]).replace("\\", "/"),
                "bdf": str(j["bdf"]),
                "stage": int(j.get("stage", 0)),
                "required_outputs": list(j.get("required_outputs", [".op2"])),
                "compact_op4": bool(j.get("compact_op4", True)),
                "num_modes": int(j.get("num_modes", 36)),
            }
        )
    return {"batch_name": batch_name, "jobs": cleaned}


def _run_paramiko_helper(payload: dict[str, Any], password: str, timeout: int = 1800) -> dict[str, Any]:
    """Execute SSH/SFTP operation via D:/anaconda3/python.exe (which has paramiko installed)."""
    helper_code = textwrap.dedent(
        """\
        import json, os, posixpath, sys, tarfile, io, shlex
        from pathlib import Path
        import paramiko

        req = json.loads(sys.stdin.read())
        pw = os.environ["CH4_SSH_PASSWORD"]
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(
            req["host"], port=int(req["port"]), username=req["username"], password=pw,
            timeout=30, allow_agent=False, look_for_keys=False
        )

        def exec_cmd(cmd, cmd_timeout=600):
            _, out, err = client.exec_command(cmd, timeout=cmd_timeout)
            rc = out.channel.recv_exit_status()
            return rc, out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace")

        action = req["action"]
        res = {"action": action}
        try:
            if action == "upload_tar":
                local_dir = Path(req["local_dir"])
                remote_dir = req["remote_dir"]
                include_exts = set(req.get("include_exts", [".bdf", ".json", ".py", ".csv"]))
                exec_cmd(f"mkdir -p '{remote_dir}'")
                tar_local = local_dir / "_upload_bundle.tar.gz"
                count = 0
                with tarfile.open(tar_local, "w:gz", compresslevel=3) as tf:
                    for p in sorted(local_dir.rglob("*")):
                        if p.is_file() and p.name != "_upload_bundle.tar.gz":
                            if not include_exts or p.suffix.lower() in include_exts:
                                tf.add(p, arcname=p.relative_to(local_dir).as_posix())
                                count += 1
                sftp = client.open_sftp()
                remote_tar = posixpath.join(remote_dir, "_upload_bundle.tar.gz")
                sftp.put(str(tar_local), remote_tar)
                sftp.close()
                tar_local.unlink(missing_ok=True)
                rc, o, e = exec_cmd(f"cd '{remote_dir}' && tar -xzf _upload_bundle.tar.gz && rm -f _upload_bundle.tar.gz")
                res.update({"uploaded_files": count, "rc": rc, "stdout": o, "stderr": e})

            elif action == "run_batch":
                remote_dir = req["remote_dir"]
                py = req["python_bin"]
                cmd = (
                    f"cd '{remote_dir}' && {py} -u remote_pool.py "
                    f"--manifest manifest.json --workers {req['workers']} --smp {req['smp']} "
                    f"--memory {req['memory']} --timeout {req['job_timeout']} "
                    f"--nastran-bin '{req['nastran_bin']}' --scratch-root '{req['scratch_root']}'"
                )
                rc, o, e = exec_cmd(cmd, cmd_timeout=int(req.get("batch_timeout", 7200)))
                res.update({"rc": rc, "stdout": o, "stderr": e})

            elif action == "download_results":
                local_dir = Path(req["local_dir"])
                remote_dir = req["remote_dir"]
                patterns = req.get("patterns", ["*.f06", "*.log", "gaf_*.op4", "native_basis_compact.npz", "batch_status.json"])
                find_expr = " -o ".join("-name " + shlex.quote(str(pat)) for pat in patterns)
                remote_tar = posixpath.join(remote_dir, "_results_bundle.tar.gz")
                cmd = (
                    f"cd '{remote_dir}' && "
                    f"find . -type f \\( {find_expr} \\) -print0 | "
                    f"tar --null -T - -czf _results_bundle.tar.gz"
                )
                rc, o, e = exec_cmd(cmd, cmd_timeout=600)
                if rc != 0:
                    res.update({"rc": rc, "stdout": o, "stderr": e})
                else:
                    local_tar = local_dir / "_results_bundle.tar.gz"
                    sftp = client.open_sftp()
                    sftp.get(remote_tar, str(local_tar))
                    sftp.close()
                    exec_cmd(f"rm -f '{remote_tar}'")
                    extracted = 0
                    with tarfile.open(local_tar, "r:gz") as tf:
                        for member in tf.getmembers():
                            if member.isfile():
                                tf.extract(member, path=local_dir)
                                extracted += 1
                    local_tar.unlink(missing_ok=True)
                    res.update({"rc": 0, "extracted_files": extracted})

            elif action == "exec":
                rc, o, e = exec_cmd(req["command"], cmd_timeout=int(req.get("cmd_timeout", 120)))
                res.update({"rc": rc, "stdout": o, "stderr": e})
            else:
                raise ValueError(f"Unknown action: {action}")
        finally:
            client.close()
        print(json.dumps(res, ensure_ascii=False))
        """
    )
    env = os.environ.copy()
    env["CH4_SSH_PASSWORD"] = password
    proc = subprocess.run(
        [REMOTE_SERVER["local_paramiko_python"], "-B", "-c", helper_code],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote helper failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    # Filter deprecation warnings printed to stdout/stderr; last line is JSON
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def submit_and_fetch_remote_batch(
    local_batch_dir: str | Path,
    batch_name: str,
    jobs: list[dict[str, Any]],
    *,
    password: str | None = None,
    workers: int | None = None,
    smp: int | None = None,
    memory: str | None = None,
    download_op2: bool = True,
    download_patterns: list[str] | None = None,
    compact_op4: bool = True,
    batch_timeout: int = 7200,
) -> dict[str, Any]:
    """Upload decks, execute the remote pool, and download selected results.

    local_batch_dir is resolved from cwd; batch_name is a safe relative name under
    REMOTE_SERVER.remote_root. jobs contain unique id, relative rel_dir, BDF
    basename, optional stage=0, required_outputs=[".op2"], num_modes=36 and
    compact_op4=True. Only BDF/JSON/PY files upload; basis NPZ is never uploaded.
    password=None uses get_ssh_password(); env precedence is documented there.
    workers/smp/memory=None use REMOTE_SERVER defaults 24/1/10gb; limits are
    72 threads and 32 licenses. batch_timeout=7200 s; per-job timeout=1800 s.
    download_op2=True adds *.op2. download_patterns=None selects F06/log,
    gaf_*.op4, native_basis_compact.npz and batch_status.json; explicit patterns
    completely replace this list. compact_op4=False keeps/downloads the full
    basis; per-job values override it. Native PASS is reusable only with all
    required outputs and valid compact dimensions. Failures retain the basis.
    Returns upload/run/download/status dictionaries; transport errors raise.
    """
    password = password or get_ssh_password()
    w = int(workers if workers is not None else REMOTE_SERVER["max_workers"])
    s = int(smp if smp is not None else REMOTE_SERVER["smp_per_job"])
    mem = str(memory if memory is not None else REMOTE_SERVER["memory_per_job"])
    validate_thread_budget(w, s)

    local_dir = Path(local_batch_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_batch_manifest(batch_name, [dict(j, compact_op4=j.get("compact_op4", compact_op4)) for j in jobs])
    (local_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (local_dir / "remote_pool.py").write_text(REMOTE_POOL_SCRIPT, encoding="utf-8", newline="\n")

    remote_dir = posixpath.join(REMOTE_SERVER["remote_root"], batch_name)
    base_req = {
        "host": REMOTE_SERVER["host"],
        "port": REMOTE_SERVER["port"],
        "username": REMOTE_SERVER["username"],
        "remote_dir": remote_dir,
        "local_dir": str(local_dir),
    }

    up = _run_paramiko_helper({**base_req, "action": "upload_tar", "include_exts": [".bdf", ".json", ".py"]}, password)
    if up.get("rc", 1) != 0:
        raise RuntimeError(f"Upload failed: {up}")

    run_res = _run_paramiko_helper(
        {
            **base_req,
            "action": "run_batch",
            "python_bin": REMOTE_SERVER["python_bin"],
            "nastran_bin": REMOTE_SERVER["nastran_bin"],
            "scratch_root": REMOTE_SERVER["remote_scratch_root"],
            "workers": w,
            "smp": s,
            "memory": mem,
            "job_timeout": REMOTE_SERVER["timeout_seconds"],
            "batch_timeout": batch_timeout,
        },
        password,
        timeout=batch_timeout + 120,
    )

    patterns = list(download_patterns) if download_patterns is not None else ["*.f06", "*.log", "gaf_*.op4", "native_basis_compact.npz", "batch_status.json"]
    if not compact_op4 and download_patterns is None:
        patterns.append("native_basis.op4")
    if download_op2 and download_patterns is None:
        patterns.append("*.op2")
    dl = _run_paramiko_helper({**base_req, "action": "download_results", "patterns": patterns}, password, timeout=900)
    if dl.get("rc", 1) != 0:
        raise RuntimeError(f"Download failed: {dl}")

    status_file = local_dir / "batch_status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else {}
    return {"upload": up, "run": run_res, "download": dl, "status": status}
