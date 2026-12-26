"""Offline unit tests for Ch4 v2 thermal presets, output isolation, dual-node cluster caps, and Ch5 decoupling."""

from __future__ import annotations

import dataclasses
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Nastran import ch4_config, ch4_dual_remote
from Nastran.ch5_rt_ase import config as ch5_config
from Nastran.ch5_rt_ase.thermal_modulus_sweep import (
    ALLOW_E0_MPA,
    build_ch4_stress_linkage,
    scale_thermal_modulus_parameters,
)
from Nastran.rt_common import baseline, cluster


class ThermalPresetsAndDecouplingTests(unittest.TestCase):
    def test_t177_all_mach_and_legacy_presets(self) -> None:
        self.assertEqual(baseline.THERMAL_PROFILE_DEFAULT_CH4_V2, "T177_2024T3")
        self.assertEqual(set(baseline.THERMAL_PROFILES), {"T177_2024T3", "ALL_MACH_T177", "LEGACY_RE05"})
        self.assertEqual(ch4_config.FLIGHT_CONDITIONS, baseline.FLIGHT_CONDITIONS_LEGACY)
        self.assertEqual(ch4_config.FLIGHT_CONDITIONS_V2, baseline.get_flight_conditions("T177_2024T3"))
        self.assertEqual(ch4_config.FLIGHT_CONDITIONS_ALL_MACH_T177, baseline.get_flight_conditions("ALL_MACH_T177"))

        v2 = baseline.get_flight_conditions("T177_2024T3")
        self.assertEqual([fc.e_ratio for fc in v2], [1.0, 1.0, 0.85, 0.85, 0.85])
        self.assertEqual([fc.sigma_ratio for fc in v2], [1.0, 1.0, 0.85, 0.85, 0.85])
        self.assertAlmostEqual(v2[0].e_gpa, 70.0, places=9)
        self.assertAlmostEqual(v2[0].sigma_allow_mpa, 233.33333333333334, places=6)
        for fc in v2[2:]:
            self.assertAlmostEqual(fc.e_gpa, 59.5, places=9)
            self.assertAlmostEqual(fc.sigma_allow_mpa, 198.33333333333334, places=6)

        all_t177 = baseline.get_flight_conditions("ALL_MACH_T177")
        self.assertEqual([fc.e_ratio for fc in all_t177], [0.85] * 5)
        self.assertEqual([fc.sigma_ratio for fc in all_t177], [0.85] * 5)
        for fc in all_t177:
            self.assertAlmostEqual(fc.e_gpa, 59.5, places=9)
            self.assertAlmostEqual(fc.sigma_allow_mpa, 198.33333333333334, places=6)

        legacy = baseline.get_flight_conditions("LEGACY_RE05")
        self.assertEqual([fc.e_ratio for fc in legacy], [1.0, 1.0, 0.8, 0.5, 0.5])
        self.assertEqual([fc.sigma_ratio for fc in legacy], [1.0, 1.0, 0.8, 0.5, 0.5])
        self.assertEqual(legacy, baseline.FLIGHT_CONDITIONS)

        with self.assertRaises(ValueError):
            baseline.get_flight_conditions("UNKNOWN_PROFILE")

    def test_sigma_ratio_strictly_decoupled_from_e_ratio(self) -> None:
        fc_v2_ma8 = baseline.get_flight_conditions("T177_2024T3")[3]
        perturbed = dataclasses.replace(fc_v2_ma8, e_ratio=0.50)
        self.assertAlmostEqual(perturbed.e_gpa, 35.0, places=9)
        self.assertAlmostEqual(perturbed.sigma_ratio, 0.85, places=9)
        self.assertAlmostEqual(perturbed.sigma_allow_mpa, 198.33333333333334, places=6)

        custom = baseline.get_flight_conditions("T177_2024T3", e_ratios=(1.0, 1.0, 0.8, 0.5, 0.5))
        self.assertEqual([c.e_ratio for c in custom], [1.0, 1.0, 0.8, 0.5, 0.5])
        self.assertEqual([c.sigma_ratio for c in custom], [1.0, 1.0, 0.85, 0.85, 0.85])
        self.assertAlmostEqual(custom[3].e_gpa, 35.0, places=9)
        self.assertAlmostEqual(custom[3].sigma_allow_mpa, 198.33333333333334, places=6)

        # Positional construction without sigma_ratio preserves legacy fallback to e_ratio
        fc_pos = baseline.FlightCondition(0, "Ma0p6", 0.6, 5.0, 1.0, 0.8, "dlm", -0.15, 4.0, 0.7, 320.0)
        self.assertAlmostEqual(fc_pos.sigma_ratio, 0.8, places=12)
        with self.assertRaises(ValueError):
            baseline.FlightCondition(0, "Ma0p6", 0.6, 5.0, 1.0, 0.8, "dlm", -0.15, 4.0, 0.7, 320.0, sigma_ratio=0.0)


class OutputIsolationTests(unittest.TestCase):
    def test_ch4_v2_output_root_and_write_guard(self) -> None:
        self.assertEqual(ch4_config.CH4_OUTPUT_ROOT.name, "MA37B_RT_Ch4_Static_Aeroelastic")
        self.assertEqual(ch4_config.CH4_V2_OUTPUT_ROOT.name, "MA37B_RT_Ch4_Static_Aeroelastic_v2")
        self.assertEqual(ch4_config.ch4_output_root("ch4_v2"), ch4_config.CH4_V2_OUTPUT_ROOT)
        self.assertEqual(ch4_config.ch4_output_root("T177_2024T3"), ch4_config.CH4_V2_OUTPUT_ROOT)
        self.assertEqual(ch4_config.ch4_output_root("ch4"), ch4_config.CH4_OUTPUT_ROOT)
        self.assertEqual(ch4_config.ch4_output_root("LEGACY_RE05"), ch4_config.CH4_OUTPUT_ROOT)
        with self.assertRaises(ValueError):
            ch4_config.ch4_output_root("invalid")

        inside = ch4_config.ch4_v2_output_path(ch4_config.CH4_V2_OUTPUT_ROOT / "step5_doe_7d/test.json")
        self.assertTrue(str(inside).endswith("test.json"))
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_output_path(ch4_config.CH4_OUTPUT_ROOT / "step5_doe_7d/test.json")
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_output_path(ch4_config.CH4_V2_OUTPUT_ROOT / "../MA37B_RT_Ch4_Static_Aeroelastic/bad.json")


class DualNodeClusterAndRemoteTests(unittest.TestCase):
    def test_authorized_caps_and_ch4_v2_node_specs(self) -> None:
        self.assertEqual(cluster.AUTHORIZED_NODE_THREAD_CAPS["6002"], 68)
        self.assertEqual(cluster.AUTHORIZED_NODE_THREAD_CAPS["3389"], 224)

        n6002 = ch4_dual_remote.get_ch4_node_spec("6002")
        self.assertEqual(n6002["remote_root"], "/home/panx/Documents/MA37B_RT_Ch4_Static_Aeroelastic_v2")
        self.assertEqual(n6002["remote_scratch_root"], "/tmp/panx_ch4_v2_scratch")
        self.assertEqual(n6002["max_total_threads"], 68)
        self.assertEqual(n6002["max_licenses"], 32)
        self.assertEqual(n6002["max_parallel_tokens"], 32)

        n3389 = ch4_dual_remote.get_ch4_node_spec("3389")
        self.assertEqual(n3389["remote_root"], "/home/panx/Documents/Nastran/MA37B_RT_Ch4_Static_Aeroelastic_v2")
        self.assertEqual(n3389["remote_scratch_root"], "/tmp/nastran_scr_panx_ch4_v2")
        self.assertEqual(n3389["max_total_threads"], 224)
        self.assertEqual(n3389["max_licenses"], 32)
        self.assertEqual(n3389["max_parallel_tokens"], 32)
        self.assertEqual(n3389["env_script"], "/home/panx/Downloads/MSC.Nastran.2024.2.Linux64-SSQ/msc_nastran_2024_2.env")
        self.assertIn("pyNastran", n3389["python_bin"])

        self.assertEqual(ch4_dual_remote.validate_ch4_node_budget("3389", 180, 1), {"workers": 32, "smp": 1, "total_threads": 32})
        self.assertEqual(ch4_dual_remote.validate_ch4_node_budget("6002", 180, 1), {"workers": 32, "smp": 1, "total_threads": 32})
        self.assertEqual(ch4_dual_remote.validate_ch4_node_budget("3389", 180, 2), {"workers": 16, "smp": 2, "total_threads": 32})
        self.assertEqual(ch4_dual_remote.validate_ch4_node_budget("6002", 180, 2), {"workers": 16, "smp": 2, "total_threads": 32})

    def test_sharding_balance_and_group_locality(self) -> None:
        jobs = [
            {"id": f"D{i:02d}_{kind}", "rel_dir": f"samples/D{i:02d}/{kind}", "bdf": "main.bdf", "stage": 0}
            for i in range(12)
            for kind in ("sol103", "gaf_dlm", "gaf_z51")
        ]
        shards = ch4_dual_remote.shard_jobs_across_nodes(
            jobs,
            nodes=("3389", "6002"),
            group_key=lambda j: j["rel_dir"].split("/")[1],
        )
        self.assertEqual(len(shards["3389"]), 18)
        self.assertEqual(len(shards["6002"]), 18)
        ids_3389 = {j["id"] for j in shards["3389"]}
        ids_6002 = {j["id"] for j in shards["6002"]}
        self.assertEqual(ids_3389 & ids_6002, set())
        self.assertEqual(ids_3389 | ids_6002, {j["id"] for j in jobs})
        # Every sample's 3 jobs stay on one node
        for i in range(12):
            sample_ids = {f"D{i:02d}_sol103", f"D{i:02d}_gaf_dlm", f"D{i:02d}_gaf_z51"}
            self.assertTrue(sample_ids <= ids_3389 or sample_ids <= ids_6002)

    def test_deck_closure_and_worker_render_compact_roundtrip(self) -> None:
        from pyNastran.op4.op4 import write_op4

        for node in ("3389", "6002"):
            src = ch4_dual_remote.render_ch4_remote_worker(node)
            compile(src, f"ch4_dual_worker_{node}.py", "exec")
            if node == "3389":
                self.assertIn("msc_nastran_2024_2.env", src)
                self.assertIn("MAX_THREADS = 224", src)
            else:
                self.assertIn("MAX_THREADS = 68", src)
            self.assertIn("MAX_TOKENS = 32", src)
            self.assertIn("MAX_LICENSES = 32", src)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "shapes/M00/aero_sub3").mkdir(parents=True)
            (root / "shapes/M00/aero_sub3/aero.bdf").write_text("$ aero\n", encoding="ascii")
            (root / "samples/D00/gaf_dlm").mkdir(parents=True)
            (root / "samples/D00/structure.bdf").write_text("$ struct\n", encoding="ascii")
            (root / "samples/D00/gaf_dlm/main_sol145.bdf").write_text(
                "INCLUDE '../structure.bdf'\nINCLUDE '../../../shapes/M00/aero_sub3/aero.bdf'\nENDDATA\n",
                encoding="ascii",
            )
            jobs = [{"id": "D00_dlm", "rel_dir": "samples/D00/gaf_dlm", "bdf": "main_sol145.bdf", "required_outputs": ["native_basis.op4"], "num_modes": 8}]
            closure = ch4_dual_remote.collect_job_closure(root, jobs)
            rels = [p.relative_to(root).as_posix() for p in closure]
            self.assertEqual(
                rels,
                [
                    "samples/D00/gaf_dlm/main_sol145.bdf",
                    "samples/D00/structure.bdf",
                    "shapes/M00/aero_sub3/aero.bdf",
                ],
            )

            # Offline worker test: reused PASS + automatic OP4 compaction + solver_state.json
            worker_src = ch4_dual_remote.render_ch4_remote_worker("3389")
            worker_script = root / "ch4_dual_worker_3389.py"
            worker_script.write_text(worker_src, encoding="utf-8")
            jdir = root / "samples/D00/gaf_dlm"
            (jdir / "main_sol145.f06").write_text("NORMAL RUN\nEND OF JOB\n", encoding="utf-8")
            (jdir / "main_sol145.log").write_text("Analysis complete 0\n", encoding="utf-8")
            n = 8
            p = np.zeros((21, n + 3))
            p[:18, :n] = np.random.default_rng(3).normal(size=(18, n))
            p[18:, n:] = np.eye(3)
            basis = {"MHH": np.eye(n + 3), "KHH": np.eye(n + 3), "PHDH": p, "EPHI": p[18:]}
            op4 = jdir / "native_basis.op4"
            write_op4(str(op4), {k: (2, v) for k, v in basis.items()}, is_binary=False)

            ns = {"__name__": "offline_dual_worker", "__file__": str(worker_script)}
            exec(worker_src, ns)
            real_run = subprocess.run

            def compact_only(cmd, **kwargs):
                self.assertEqual(cmd[:3], [sys.executable, str(worker_script), "--compact-op4"])
                return real_run(cmd, **kwargs)

            with patch("subprocess.run", side_effect=compact_only):
                res = ns["run_one"](jobs[0], root, "forbidden_nastran", root / "scratch", 1, "10gb", 60)
            self.assertEqual(res["status"], "REUSED_PASS")
            self.assertFalse(op4.exists())
            self.assertTrue((jdir / "native_basis_compact.npz").is_file())
            st = json.loads((jdir / "solver_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], "REUSED_PASS")
            self.assertEqual(st["node"], "3389")

            # FATAL message in F06 or nonzero Analysis complete in log must reject PASS
            (jdir / "main_sol145.f06").write_text("USER FATAL MESSAGE 999\nEND OF JOB\n", encoding="utf-8")
            self.assertFalse(ns["job_passed"](jdir, "main_sol145", ["native_basis.op4"], True, 8))
            (jdir / "main_sol145.f06").write_text("NORMAL RUN\nEND OF JOB\n", encoding="utf-8")
            (jdir / "main_sol145.log").write_text("Analysis complete 1\n", encoding="utf-8")
            self.assertFalse(ns["job_passed"](jdir, "main_sol145", ["native_basis.op4"], True, 8))
            (jdir / "main_sol145.log").write_text("Analysis complete 0\n", encoding="utf-8")
            self.assertTrue(ns["job_passed"](jdir, "main_sol145", ["native_basis.op4"], True, 8))

    def test_submit_poll_fetch_fail_closed_and_mock_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for sid in ("D00", "D01"):
                d = root / "samples" / sid / "sol103"
                d.mkdir(parents=True)
                (d / "main_sol103.bdf").write_text("SOL 103\nENDDATA\n", encoding="ascii")
            jobs = [
                {"id": "D00_sol103", "rel_dir": "samples/D00/sol103", "bdf": "main_sol103.bdf"},
                {"id": "D01_sol103", "rel_dir": "samples/D01/sol103", "bdf": "main_sol103.bdf"},
            ]
            # Fail-closed when run=False
            with self.assertRaisesRegex(ValueError, "run=True"):
                ch4_dual_remote.submit_dual_node_batch(
                    root, "test_batch", jobs, run=False, local_output_guard=lambda p: p.resolve()
                )

            # Mocked dual-node submit + poll + fetch roundtrip
            remote_state: dict[str, dict[str, bytes]] = {"3389": {}, "6002": {}}

            class FakeClient:
                def __init__(self, node: str, **kwargs) -> None:
                    self.node = str(node)
                    self.spec = ch4_dual_remote.get_ch4_node_spec(self.node)
                    self.remote_root = self.spec["remote_root"]
                    self.last_manifest = None

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return None

                def remote_path(self, rel: str) -> str:
                    return f"{self.remote_root}/{rel}"

                def read_json(self, rel: str):
                    if rel.endswith(f"batch_status_{self.node}.json"):
                        raw = remote_state[self.node].get(rel)
                        if raw is None:
                            raise FileNotFoundError(rel)
                        return json.loads(raw.decode("utf-8"))
                    raise FileNotFoundError(rel)

                def upload(self, local: Path, rel: str) -> None:
                    remote_state[self.node][rel] = Path(local).read_bytes()

                def upload_text(self, text: str, rel: str) -> None:
                    remote_state[self.node][rel] = text.encode("utf-8")
                    if f"manifest_{self.node}.json" in rel:
                        man = json.loads(text)
                        status_payload = {
                            "state": "COMPLETED",
                            "node": self.node,
                            "batch_name": man["batch_name"],
                            "pid": 4321 if self.node == "3389" else 8765,
                            "total": len(man["jobs"]),
                            "done": len(man["jobs"]),
                            "counts": {"PASS": len(man["jobs"])},
                            "results": [{"id": j["id"], "status": "PASS", "node": self.node} for j in man["jobs"]],
                        }
                        remote_state[self.node][f"{man['batch_name']}/batch_status_{self.node}.json"] = (
                            json.dumps(status_payload).encode("utf-8")
                        )

                def command(self, cmd: str, *, timeout: int = 120) -> str:
                    if "tarfile.open" in cmd:
                        return "2\n"
                    if "rglob(" in cmd:
                        return "[]\n"
                    if "nohup" in cmd:
                        # Guard against POSIX dash precedence bug: `cd ... && nohup ... &` backgrounds a subshell keeping SSH stdout open.
                        if "&& nohup" in cmd or "|| exit 1; nohup " not in cmd:
                            raise AssertionError(f"Unsafe nohup shell precedence: {cmd}")
                        return "4321\n" if self.node == "3389" else "8765\n"
                    if "kill -0" in cmd:
                        return "DEAD\n"
                    return "ok\n"

                def download(self, rel: str, local: Path) -> Path:
                    # Build a synthetic results tar containing batch_status_<node>.json and one f06
                    batch = rel.split("/")[0]
                    status_bytes = remote_state[self.node][f"{batch}/batch_status_{self.node}.json"]
                    status_obj = json.loads(status_bytes.decode("utf-8"))
                    with tarfile.open(local, "w:gz") as tf:
                        ti = tarfile.TarInfo(name=f"batch_status_{self.node}.json")
                        ti.size = len(status_bytes)
                        tf.addfile(ti, io.BytesIO(status_bytes))
                        for r in status_obj["results"]:
                            sid = r["id"].split("_")[0]
                            data = b"END OF JOB\n"
                            fi = tarfile.TarInfo(name=f"samples/{sid}/sol103/main_sol103.f06")
                            fi.size = len(data)
                            tf.addfile(fi, io.BytesIO(data))
                    return local

            with patch.object(ch4_dual_remote, "Ch4NodeClient", FakeClient):
                out = ch4_dual_remote.run_dual_node_batch(
                    root,
                    "test_batch",
                    jobs,
                    run=True,
                    password="secret",
                    poll_interval_s=0.01,
                    local_output_guard=lambda p: p.resolve(),
                )
            self.assertEqual(out["status"]["state"], "COMPLETED")
            self.assertEqual(out["status"]["done"], 2)
            self.assertTrue((root / "batch_status.json").is_file())
            self.assertTrue((root / "samples/D00/sol103/main_sol103.f06").is_file())
            self.assertTrue((root / "samples/D01/sol103/main_sol103.f06").is_file())

    def test_duplicate_rel_dir_dead_pid_retry_and_poll_toctou_race(self) -> None:
        # 1) Duplicate rel_dir must be rejected within a batch and across explicit shards
        dup_jobs = [
            {"id": "j1", "rel_dir": "samples/D00/sol103", "bdf": "a.bdf"},
            {"id": "j2", "rel_dir": "samples/D00/sol103", "bdf": "b.bdf"},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate job rel_dir"):
            ch4_dual_remote.validate_ch4_jobs("b1", dup_jobs)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "Duplicate job rel_dir"):
                ch4_dual_remote.submit_dual_node_batch(
                    td,
                    "b1",
                    sharded_jobs={"3389": [dup_jobs[0]], "6002": [dup_jobs[1]]},
                    run=True,
                    password="secret",
                    local_output_guard=lambda p: p.resolve(),
                )

        # 2) _assert_no_active_jobs uses a single remote probe: blocks live PID, allows stale dead-PID retry
        class ProbeClient:
            def __init__(self, probe_json: str) -> None:
                self.node = "3389"
                self.spec = ch4_dual_remote.get_ch4_node_spec("3389")
                self.probe_json = probe_json
                self.cmds: list[str] = []

            def remote_path(self, rel: str) -> str:
                return f"{self.spec['remote_root']}/{rel}"

            def command(self, cmd: str, *, timeout: int = 120) -> str:
                self.cmds.append(cmd)
                return self.probe_json + "\n"

        jobs = ch4_dual_remote.validate_ch4_jobs(
            "b1",
            [
                {"id": "D00_sol103", "rel_dir": "samples/D00/sol103", "bdf": "main.bdf"},
                {"id": "D01_sol103", "rel_dir": "samples/D01/sol103", "bdf": "main.bdf"},
            ],
        )["jobs"]
        live_cli = ProbeClient(json.dumps([{"rel_dir": "samples/D01/sol103", "status": "RUNNING", "pid": 9999}]))
        with self.assertRaisesRegex(ValueError, "active job D01_sol103.*pid=9999"):
            ch4_dual_remote._assert_no_active_jobs(live_cli, "b1", jobs)
        self.assertEqual(len(live_cli.cmds), 1)
        self.assertIn("/proc/{pid}", live_cli.cmds[0])

        stale_cli = ProbeClient("[]")
        ch4_dual_remote._assert_no_active_jobs(stale_cli, "b1", jobs)
        self.assertEqual(len(stale_cli.cmds), 1)
        # Execute the real probe snippet offline against live vs dead PIDs
        import os as _os
        import shlex as _shlex
        probe_tokens = _shlex.split(stale_cli.cmds[0])
        probe_code = probe_tokens[probe_tokens.index("-c") + 1].rstrip(";")
        with tempfile.TemporaryDirectory() as td:
            p_live = Path(td) / "samples/D00/sol103/solver_state.json"
            p_dead = Path(td) / "samples/D01/sol103/solver_state.json"
            p_live.parent.mkdir(parents=True)
            p_dead.parent.mkdir(parents=True)
            # In child subprocess, os.getpid() is the child's own PID; verify probe parses & filters dead PIDs
            p_dead.write_text(json.dumps({"status": "RUNNING", "pid": 99999999}), encoding="utf-8")
            proc = subprocess.run([sys.executable, "-c", probe_code], cwd=td, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(proc.stdout.strip()), [])
            # Verify live-PID detection directly in-process via exec on compiled probe_code
            p_live.write_text(json.dumps({"status": "RUNNING", "pid": _os.getpid()}), encoding="utf-8")
            prev_cwd = _os.getcwd()
            try:
                _os.chdir(td)
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    exec(compile(probe_code, "probe_script.py", "exec"), {})
                found = json.loads(buf.getvalue().strip())
                self.assertEqual([e["rel_dir"] for e in found], ["samples/D00/sol103"])
            finally:
                _os.chdir(prev_cwd)

        # 3) poll_node_batch TOCTOU race: RUNNING -> kill -0 DEAD -> re-read COMPLETED must NOT report DEAD_INCOMPLETE
        class ToctouClient:
            reads: list[dict] = []

            def __init__(self, node: str, **kwargs) -> None:
                self.node = node
                self.idx = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read_json(self, rel: str):
                val = self.reads[min(self.idx, len(self.reads) - 1)]
                self.idx += 1
                return val

            def command(self, cmd: str, *, timeout: int = 120) -> str:
                return "DEAD\n"

        ToctouClient.reads = [
            {"state": "RUNNING", "pid": 4321, "done": 9, "total": 10},
            {"state": "COMPLETED", "pid": 4321, "done": 10, "total": 10},
        ]
        with patch.object(ch4_dual_remote, "Ch4NodeClient", ToctouClient):
            snap = ch4_dual_remote.poll_node_batch("3389", "b1", pid=4321, password="secret")
        self.assertEqual(snap["state"], "COMPLETED")
        self.assertEqual(snap["done"], 10)

        # Real crash: RUNNING -> DEAD -> still RUNNING => DEAD_INCOMPLETE
        ToctouClient.reads = [
            {"state": "RUNNING", "pid": 4321, "done": 4, "total": 10},
            {"state": "RUNNING", "pid": 4321, "done": 4, "total": 10},
        ]
        with patch.object(ch4_dual_remote, "Ch4NodeClient", ToctouClient):
            crashed = ch4_dual_remote.poll_node_batch("3389", "b1", pid=4321, password="secret")
        self.assertEqual(crashed["state"], "DEAD_INCOMPLETE")


class Ch5ThermalDecouplingTests(unittest.TestCase):
    def test_ch5_config_retains_re05_boundary_with_decoupled_sigma_allow(self) -> None:
        cfg = ch5_config.load_config()
        self.assertEqual(cfg["thermal_spec"]["nominal_profile"], "T177_2024T3")
        self.assertTrue(cfg["thermal_spec"]["sigma_allow_decoupled_from_E_scan"])
        self.assertEqual(cfg["thermal_spec"]["robustness_min_e_ratio"], 0.5)
        self.assertEqual([c["E_GPa"] for c in cfg["conditions"]], [70, 70, 56, 35, 35])
        self.assertEqual([c["E_nominal_GPa"] for c in cfg["conditions"]], [70, 70, 59.5, 59.5, 59.5])
        self.assertEqual([c["E_robustness_GPa"] for c in cfg["conditions"]], [70, 70, 56, 35, 35])
        expected_allow = [233.333333, 233.333333, 198.333333, 198.333333, 198.333333]
        for cond, exp in zip(cfg["conditions"], expected_allow):
            self.assertAlmostEqual(cond["sigma_allow_MPa"], exp, places=5)
            self.assertAlmostEqual(cond["sigma_allow_nominal_MPa"], exp, places=5)
        self.assertEqual(cfg["remote"]["max_total_threads"], 68)

    def test_ch5_thermal_sweep_python_and_matlab_decoupling(self) -> None:
        # Decoupled scale_thermal_modulus_parameters holds sigma_allow constant across E perturbations
        _, _, allow_35 = scale_thermal_modulus_parameters([10.0], [100.0], 59.5, 35.0, decouple_sigma_allow=True)
        _, _, allow_70 = scale_thermal_modulus_parameters([10.0], [100.0], 59.5, 70.0, decouple_sigma_allow=True)
        self.assertAlmostEqual(allow_35, ALLOW_E0_MPA * 0.85, places=6)
        self.assertAlmostEqual(allow_70, ALLOW_E0_MPA * 0.85, places=6)
        _, _, allow_explicit = scale_thermal_modulus_parameters([10.0], [100.0], 59.5, 35.0, sigma_ratio=0.90)
        self.assertAlmostEqual(allow_explicit, ALLOW_E0_MPA * 0.90, places=6)
        # Legacy coupled behavior remains intact when decoupled flags omitted
        _, _, allow_legacy = scale_thermal_modulus_parameters([10.0], [100.0], 56.0, 35.0)
        self.assertAlmostEqual(allow_legacy, ALLOW_E0_MPA * 0.5, places=6)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def _mk_stress(p995: float) -> dict:
                return {"maneuver_2p5g_stress": {"sigma_allow_mpa": 198.333333, "lifting_surface_max_p995_mpa": p995, "stress_ratio_p995": p995 / 198.333333}}
            s4 = {"configs": {k: {"per_mach": {t: _mk_stress(120.0) for t in ("Ma4p0", "Ma8p0", "Ma12p0")}} for k in ("M00_ref", "PF_R_star", "PM_R_star_Ma4p0", "PM_R_star_Ma8p0", "PM_R_star_Ma12p0")}}
            s8 = {"native_configs": {k: {"per_mach": {t: _mk_stress(110.0) for t in ("Ma4p0", "Ma8p0", "Ma12p0")}} for k in ("M00_ref_S", "PF_S_star", "PM_S_star_Ma4p0", "PM_S_star_Ma8p0", "PM_S_star_Ma12p0")}}
            p4, p8 = root / "s4.json", root / "s8.json"
            p4.write_text(json.dumps(s4), encoding="utf-8")
            p8.write_text(json.dumps(s8), encoding="utf-8")
            link = build_ch4_stress_linkage(p4, p8)
            self.assertTrue(link["decouple_sigma_allow"])
            ent0 = link["entries"][0]["by_reduction"]
            self.assertAlmostEqual(ent0["0"]["sigma_allow_MPa"], ALLOW_E0_MPA * 0.85, places=6)
            self.assertAlmostEqual(ent0["50"]["sigma_allow_MPa"], ALLOW_E0_MPA * 0.85, places=6)
            self.assertAlmostEqual(ent0["50"]["sigma_allow_legacy_coupled_MPa"], ALLOW_E0_MPA * 0.5, places=6)

        # Verify both MATLAB Ch5 sweep scripts expose DecoupleSigmaAllow=true by default
        m6_src = (baseline.REPO_ROOT / "matlab/ch5_rt_ase/run_ch5_rt_m6_c5_eval.m").read_text(encoding="utf-8")
        sw_src = (baseline.REPO_ROOT / "matlab/ch5_rt_ase/run_ch5_rt_thermal_modulus_sweep.m").read_text(encoding="utf-8")
        for src in (m6_src, sw_src):
            self.assertIn("options.DecoupleSigmaAllow (1,1) logical = true", src)
            self.assertIn("sigma_allow_nominal_MPa", src)


class Step9FluentConfigTests(unittest.TestCase):
    def test_step9_v2_paths_and_containment_guards(self) -> None:
        self.assertEqual(ch4_config.CH4_V2_STEP9_DIR, ch4_config.CH4_V2_OUTPUT_ROOT / "step9_aero_backsub")
        self.assertEqual(ch4_config.CH4_V2_STEP9_RESULTS_DIR, ch4_config.CH4_V2_STEP9_DIR / "results_analysis")
        self.assertEqual(ch4_config.CH4_V2_HANDOFF_V3_JSON.name, "ch4_to_ch5_rt_handoff_v3.json")
        self.assertEqual(ch4_config.CH4_V2_STEP9_VAL_ROOT.name, "MA37B_RT_Ch4_v2_Backsub_Validation")
        self.assertEqual(ch4_config.CH4_V2_STEP9_FLUENT_ROOT.name, "MA37B_RT_Ch4_v2_Backsub_Fluent_60cases")

        ok_out = ch4_config.ch4_v2_step9_output_path(ch4_config.CH4_V2_STEP9_RESULTS_DIR / "stage_b.json")
        self.assertTrue(str(ok_out).endswith("stage_b.json"))
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_output_path(ch4_config.CH4_OUTPUT_ROOT / "step9_aero_backsub/stage_b.json")
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_output_path(ch4_config.CH4_V2_STEP8_DIR / "step8_meta.json")

        ok_fl = ch4_config.ch4_v2_step9_asset_path(ch4_config.CH4_V2_STEP9_FLUENT_ROOT / "cases/c01.jou", kind="fluent")
        self.assertTrue(str(ok_fl).endswith("c01.jou"))
        ok_val = ch4_config.ch4_v2_step9_asset_path(ch4_config.CH4_V2_STEP9_VAL_ROOT / "Zero/m.msh", kind="validation")
        self.assertTrue(str(ok_val).endswith("m.msh"))
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_asset_path(
                ch4_config.MODEL_DESIGN_ROOT / "MA37B_RT_Ch4_Static_Backsub_Fluent_60cases/bad.jou", kind="fluent"
            )
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_asset_path(
                ch4_config.MODEL_DESIGN_ROOT / "MA37B_RT_Ch4_Static_Backsub_Validation/bad.msh", kind="validation"
            )
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_asset_path(ch4_config.CH4_V2_STEP9_FLUENT_ROOT, kind="other")

    def test_step9_v2_dual_node_fluent_specs_and_license_plans(self) -> None:
        self.assertEqual(ch4_config.CH4_V2_STEP9_FLUENT_NODES, ("3389", "6002"))
        s3389 = ch4_config.get_ch4_v2_fluent_node_spec("3389")
        s6002 = ch4_config.get_ch4_v2_fluent_node_spec("6002")
        expected_remote = "/home/panx/Documents/MA37B_RT_Ch4_v2_Backsub_Fluent_60cases"
        self.assertEqual(s3389["remote_root"], expected_remote)
        self.assertEqual(s6002["remote_root"], expected_remote)
        self.assertEqual(s3389["fluent_max_workers_3389"], 4)
        self.assertEqual(s3389["fluent_nproc_4w"], 56)
        self.assertEqual(s3389["max_total_threads"], 224)
        self.assertEqual(s6002["fluent_workers"], 1)
        self.assertEqual(s6002["fluent_nproc"], 68)
        self.assertEqual(s6002["max_total_threads"], 68)
        # Legacy fluent_ch4_step9 preserved intact and 6001 excluded from Ch4 v2 Step 9
        self.assertEqual(
            s3389["remote_roots"]["fluent_ch4_step9"],
            "/home/panx/Documents/MA37B_RT_Ch4_Static_Backsub_Fluent_60cases",
        )
        self.assertNotIn("fluent_ch4_v2_step9", cluster.get_node_spec("6001")["remote_roots"])
        with self.assertRaises(ValueError):
            ch4_config.get_ch4_v2_fluent_node_spec("6001")

        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("3389"),
            {"workers": 4, "nproc": 56, "total_threads": 224},
        )
        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("3389", available_licenses=4),
            {"workers": 4, "nproc": 56, "total_threads": 224},
        )
        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("3389", available_licenses=3),
            {"workers": 3, "nproc": 72, "total_threads": 216},
        )
        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("3389", available_licenses=2),
            {"workers": 2, "nproc": 72, "total_threads": 144},
        )
        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("6002"),
            {"workers": 1, "nproc": 68, "total_threads": 68},
        )
        with self.assertRaises(ValueError):
            ch4_config.resolve_ch4_v2_fluent_plan("3389", available_licenses=0)
        with self.assertRaises(ValueError):
            ch4_config.resolve_ch4_v2_fluent_plan("6002", available_licenses=True)


if __name__ == "__main__":
    unittest.main()
