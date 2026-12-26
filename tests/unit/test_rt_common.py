"""Offline unit tests for Nastran.rt_common, cluster_nodes.json, and unified RT wiring."""

from __future__ import annotations

import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from Nastran.rt_common import baseline, cluster


class _FakeChannel:
    def __init__(self, code: int = 0) -> None:
        self._code = code

    def recv_exit_status(self) -> int:
        return self._code


class _FakeStream(io.BytesIO):
    def __init__(self, data: bytes = b"", code: int = 0) -> None:
        super().__init__(data)
        self.channel = _FakeChannel(code)


class _FakeSFTP:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.renames: list[tuple[str, str]] = []
        self.closed = False

    def put(self, local: str, remote: str) -> None:
        self.files[remote] = Path(local).read_bytes()

    def get(self, remote: str, local: str) -> None:
        Path(local).write_bytes(self.files[remote])

    def posix_rename(self, src: str, dst: str) -> None:
        self.renames.append((src, dst))
        self.files[dst] = self.files.pop(src)

    def open(self, remote: str, mode: str = "r"):
        if "w" in mode:
            sftp = self

            class _Writer(io.BytesIO):
                def __exit__(self, *args):
                    sftp.files[remote] = self.getvalue()
                    return super().__exit__(*args)

            return _Writer()
        if remote not in self.files:
            raise FileNotFoundError(remote)
        return io.BytesIO(self.files[remote])

    def stat(self, remote: str):
        if remote not in self.files:
            raise FileNotFoundError(remote)
        return MagicMock(st_size=len(self.files[remote]))

    def close(self) -> None:
        self.closed = True


class _FakeSSHClient:
    def __init__(self, sftp: _FakeSFTP | None = None) -> None:
        self.sftp = sftp or _FakeSFTP()
        self.commands: list[str] = []
        self.closed = False
        self.policy = None
        self.host_keys_loaded = False
        self.transport = MagicMock()

    def load_system_host_keys(self) -> None:
        self.host_keys_loaded = True

    def set_missing_host_key_policy(self, policy) -> None:
        self.policy = policy

    def connect(self, *args, **kwargs) -> None:
        self.connect_args = args
        self.connect_kwargs = kwargs

    def get_transport(self):
        return self.transport

    def open_sftp(self) -> _FakeSFTP:
        return self.sftp

    def exec_command(self, cmd: str, timeout: int = 120):
        self.commands.append(cmd)
        if cmd.startswith("FAIL"):
            return None, _FakeStream(b"", 2), _FakeStream(b"boom", 2)
        return None, _FakeStream(b"ok\n", 0), _FakeStream(b"", 0)

    def close(self) -> None:
        self.closed = True


class BaselineTests(unittest.TestCase):
    def test_frozen_constants_and_ch4_reexports(self) -> None:
        from Nastran import ch4_config

        self.assertEqual(ch4_config.X_G_STAR_MM, baseline.X_G_STAR_MM)
        self.assertEqual(ch4_config.RAW_BDF_THICKNESS_MM, (7.0, 7.0, 7.0, 5.0))
        self.assertEqual(ch4_config.BARE_MASS_BASE_KG, baseline.BARE_MASS_BASE_KG)
        self.assertEqual(ch4_config.MASS_NS_KG, 4000.0)
        self.assertEqual(ch4_config.FLIGHT_CONDITIONS, baseline.FLIGHT_CONDITIONS)
        self.assertEqual(len(baseline.SIZING_GROUPS), 4)
        self.assertEqual(baseline.CH5_LOCKED_X_S, (1.0543, 0.5186, 1.0091, 1.5))
        self.assertEqual(baseline.CH5_LOCKED_X_W_M, 8.457)
        self.assertIs(ch4_config.get_ssh_password, cluster.get_ssh_password)

    def test_path_env_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MA37B_MODEL_DESIGN_ROOT": "D:/custom_model_design",
                "MA37B_SCULPTOR_EXE": "D:/custom/Sculptor.exe",
            },
        ):
            reloaded = importlib.reload(baseline)
            try:
                self.assertEqual(reloaded.MODEL_DESIGN_ROOT, Path("D:/custom_model_design"))
                self.assertEqual(reloaded.SCULPTOR_EXE, Path("D:/custom/Sculptor.exe"))
            finally:
                os.environ.pop("MA37B_MODEL_DESIGN_ROOT", None)
                os.environ.pop("MA37B_SCULPTOR_EXE", None)
                importlib.reload(baseline)


class ClusterRegistryTests(unittest.TestCase):
    def test_loads_default_cluster_nodes_and_profiles(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            reg = cluster.load_node_registry()
            self.assertEqual(set(reg["nodes"]), {"6002", "6001", "3389"})
            n6002 = cluster.get_node_spec("6002", profile="ch4")
            self.assertEqual(n6002["remote_root"], "/home/panx/Documents/MA37B_RT_Ch4_Static_Aeroelastic")
            self.assertEqual(n6002["remote_scratch_root"], "/tmp/panx_ch4_rt_scratch")
            self.assertEqual(n6002["ch4_max_workers"], 24)
            self.assertEqual(
                n6002["remote_roots"]["matlab_ws"],
                "/home/panx/Documents/Nastran/workspace/AeroCtrlStruc",
            )
            self.assertEqual(n6002["max_total_threads"], 68)
            self.assertEqual(
                n6002["remote_roots"]["ch4_v2"],
                "/home/panx/Documents/MA37B_RT_Ch4_Static_Aeroelastic_v2",
            )
            n3389 = cluster.get_node_spec("3389", profile="ch5_sym")
            self.assertEqual(n3389["max_total_threads"], 224)
            self.assertEqual(n3389["max_licenses"], 32)
            self.assertEqual(n3389["max_parallel_tokens"], 32)
            self.assertEqual(n3389["remote_scratch_root"], "/tmp/nastran_scr_panx")

    def test_env_overrides_and_custom_registry_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "nodes.json"
            payload = {
                "schema": "ma37b_cluster_nodes_v1",
                "defaults": {"host": "10.0.0.1", "username": "default_user"},
                "nodes": {
                    "6002": {
                        "port": 6002,
                        "remote_roots": {"matlab_ws": "/orig/ws"},
                        "scratch_roots": {},
                        "max_total_threads": 72,
                        "max_workers": 24,
                    }
                },
            }
            custom.write_text(json.dumps(payload), encoding="utf-8")
            with patch.dict(
                os.environ,
                {
                    "MA37B_CLUSTER_NODES_JSON": str(custom),
                    "MA37B_HOST_6002": "10.9.9.9",
                    "MA37B_PORT_6002": "6102",
                    "MA37B_SSH_USER": "shared_user",
                    "MA37B_REMOTE_MATLAB_WS": "/override/ws",
                },
                clear=True,
            ):
                spec = cluster.get_node_spec("6002")
                self.assertEqual(spec["host"], "10.9.9.9")
                self.assertEqual(spec["port"], 6102)
                self.assertEqual(spec["username"], "shared_user")
                self.assertEqual(spec["remote_roots"]["matlab_ws"], "/override/ws")
            with patch.dict(
                os.environ,
                {
                    "MA37B_CLUSTER_NODES_JSON": str(custom),
                    "MA37B_USER_6002": "node_user",
                    "MA37B_SSH_USER": "shared_user",
                },
                clear=True,
            ):
                self.assertEqual(cluster.get_node_spec("6002")["username"], "node_user")

    def test_validate_node_budget_caps(self) -> None:
        self.assertEqual(cluster.validate_node_budget("3389", 100, 1), {"workers": 32, "smp": 1, "total_threads": 32})
        self.assertEqual(cluster.validate_node_budget("3389", 100, 3), {"workers": 10, "smp": 3, "total_threads": 30})
        self.assertEqual(cluster.validate_node_budget("6002", 50, 3), {"workers": 10, "smp": 3, "total_threads": 30})
        self.assertEqual(cluster.validate_node_budget("6002", 50, 1, max_licenses=16)["workers"], 16)
        for bad_jobs, bad_smp in ((True, 1), (1, True), (-1, 1), (1, 0), (1, 65), (1, 225)):
            with self.assertRaises(ValueError):
                cluster.validate_node_budget("3389", bad_jobs, bad_smp)

    def test_password_precedence_and_pop(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                cluster.get_ssh_password()
        with patch.dict(os.environ, {"MA37B_SSH_PASSWORD": "a", "CH4_SSH_PASSWORD": "b"}, clear=True):
            self.assertEqual(cluster.get_ssh_password(pop=True), "a")
            self.assertNotIn("MA37B_SSH_PASSWORD", os.environ)
            self.assertEqual(cluster.get_ssh_password(), "b")


class SSHAndClientTests(unittest.TestCase):
    def test_lazy_paramiko_import_and_host_key_policies(self) -> None:
        with patch.dict(sys.modules, {"paramiko": None}):
            importlib.reload(cluster)
        # Re-bind after reload so downstream tests keep consistent references
        fake_reject_client = _FakeSSHClient()
        fake_auto_client = _FakeSSHClient()
        fake_paramiko = MagicMock()
        fake_paramiko.SSHClient.side_effect = [fake_reject_client, fake_auto_client]
        fake_paramiko.RejectPolicy.return_value = "REJECT_SENTINEL"
        fake_paramiko.AutoAddPolicy.return_value = "AUTO_SENTINEL"
        with patch.dict(sys.modules, {"paramiko": fake_paramiko}):
            c_rej = cluster.open_ssh_client("3389", password="pw", host_key_policy="reject", timeout=15, keepalive=20)
            c_auto = cluster.open_ssh_client("6002", password="pw", host_key_policy="auto", timeout=30, keepalive=0)
            with self.assertRaises(ValueError):
                cluster.open_ssh_client("3389", password="pw", host_key_policy="invalid")
        self.assertIs(c_rej, fake_reject_client)
        self.assertEqual(fake_reject_client.policy, "REJECT_SENTINEL")
        self.assertTrue(fake_reject_client.host_keys_loaded)
        fake_reject_client.transport.set_keepalive.assert_called_once_with(20)
        self.assertIs(c_auto, fake_auto_client)
        self.assertEqual(fake_auto_client.policy, "AUTO_SENTINEL")
        fake_auto_client.transport.set_keepalive.assert_not_called()

    def test_cluster_node_client_atomic_io_and_traversal(self) -> None:
        fake_ssh = _FakeSSHClient()
        with patch.object(cluster, "open_ssh_client", return_value=fake_ssh), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "case/main.bdf"
            inc = root / "case/sub.bdf"
            src.parent.mkdir(parents=True)
            inc.write_text("$ sub\n", encoding="ascii")
            src.write_text("INCLUDE 'sub.bdf'\n", encoding="ascii")
            with cluster.ClusterNodeClient("6002", remote_root="/remote/root", password="pw") as cli:
                for bad in ("", ".", "/abs", "../escape", "a/../b", "a\\b"):
                    with self.assertRaises(ValueError):
                        cli.remote_path(bad)
                seen = cli.upload_deck_closure(root, "batch1", src)
                self.assertEqual(len(seen), 2)
                self.assertIn("/remote/root/batch1/case/main.bdf", fake_ssh.sftp.files)
                self.assertIn("/remote/root/batch1/case/sub.bdf", fake_ssh.sftp.files)
                self.assertTrue(all(s.endswith(".upload") for s, _ in fake_ssh.sftp.renames))
                cli.upload_text('{"status":"PASS"}', "batch1/state.json")
                self.assertEqual(cli.read_json("batch1/state.json"), {"status": "PASS"})
                self.assertEqual(cli.stat_size("batch1/state.json"), len(b'{"status":"PASS"}'))
                self.assertIsNone(cli.stat_size("batch1/missing.json"))
                dst = root / "downloaded/state.json"
                cli.download("batch1/state.json", dst)
                self.assertEqual(json.loads(dst.read_text(encoding="utf-8")), {"status": "PASS"})
                with self.assertRaises(ValueError):
                    cli.command("FAIL")
            self.assertTrue(fake_ssh.sftp.closed)
            self.assertTrue(fake_ssh.closed)


class WiringTests(unittest.TestCase):
    def test_chapter4_module_uses_standard_import_for_same_root(self) -> None:
        from Nastran.ch5_rt_ase import config as ch5_cfg

        cfg = {"ch4_root": str(ch5_cfg.ROOT)}
        with patch.dict(sys.modules, {}, clear=False), \
             patch.object(ch5_cfg.importlib, "import_module", return_value="MOD") as imp, \
             patch.object(ch5_cfg.importlib.util, "spec_from_file_location") as sfl:
            sys.modules.pop("Nastran.ch4_config", None)
            result = ch5_cfg.chapter4_module(cfg, "ch4_config")
        self.assertEqual(result, "MOD")
        imp.assert_called_once_with("Nastran.ch4_config")
        sfl.assert_not_called()

    def test_m6_and_step9_constants_match_registry_and_baseline(self) -> None:
        from Nastran import ch4_step9_aero_backsub as s9
        from Nastran.ch5_rt_ase import m6_symmetric_pipeline as m6

        self.assertEqual(m6.LOCKED_X_S, list(baseline.CH5_LOCKED_X_S))
        self.assertEqual(m6.LOCKED_X_W, baseline.CH5_LOCKED_X_W_M)
        self.assertEqual(m6.MASS_MAX_KG, baseline.BARE_MASS_BASE_KG)
        self.assertTrue(m6.REMOTE_MATLAB_WS.endswith("/AeroCtrlStruc"))
        self.assertEqual(set(s9.NODE_SPECS), {"3389", "6001", "6002"})
        self.assertEqual(s9.NODE_SPECS["6002"]["license_server"], "1055@192.168.110.5")

    def test_ch4_remote_budget_and_rt_doe_ssh_policies(self) -> None:
        from Nastran import ch4_remote, ch4_step9_aero_backsub as s9
        from DOE_Calcu_process import run_ma37b_rt_knee_backsubstitution as knee
        from DOE_Calcu_process import run_ma37b_rt_morph_knee_backsubstitution as mknee

        ch4_remote.validate_thread_budget(22, 3)
        ch4_remote.validate_thread_budget(25, 1)
        for bad_w, bad_s in ((True, 1), (0, 1), (1, 0), (24, 3), (24, 4), (33, 1)):
            with self.assertRaises(ValueError):
                ch4_remote.validate_thread_budget(bad_w, bad_s)

        fake_paramiko = MagicMock()
        c_knee, c_s9, c_mknee = _FakeSSHClient(), _FakeSSHClient(), _FakeSSHClient()
        fake_paramiko.SSHClient.side_effect = [c_knee, c_s9, c_mknee]
        fake_paramiko.RejectPolicy.return_value = "REJECT"
        fake_paramiko.AutoAddPolicy.return_value = "AUTO"
        with patch.dict(sys.modules, {"paramiko": fake_paramiko}), \
             patch.dict(os.environ, {"MA37B_SSH_PASSWORD": "ephemeral_test_secret"}), \
             patch.object(
                 mknee.doe,
                 "user_env",
                 side_effect=lambda k: {
                     "MA37B_HOST_6001": "h6001",
                     "MA37B_PORT_6001": "6001",
                     "MA37B_USER_6001": "u6001",
                     "MA37B_SSH_PASSWORD": "user_secret",
                 }.get(k),
             ):
            self.assertIs(knee.server_connection(), c_knee)
            self.assertNotIn("MA37B_SSH_PASSWORD", os.environ)
            with patch.dict(os.environ, {"MA37B_SSH_PASSWORD": "ephemeral_test_secret"}):
                self.assertIs(s9._ssh_connect("6002"), c_s9)
            self.assertIs(mknee.connection("6001"), c_mknee)
        self.assertEqual(c_knee.policy, "REJECT")
        self.assertEqual(c_s9.policy, "AUTO")
        self.assertEqual(c_mknee.policy, "AUTO")
        expected_host = cluster.get_node_spec("3389")["host"]
        self.assertEqual(c_knee.connect_args, (expected_host,))
        self.assertEqual(c_knee.connect_kwargs["port"], 3389)
        self.assertEqual(c_mknee.connect_args, ("h6001",))
        self.assertEqual(c_mknee.connect_kwargs["username"], "u6001")

    def test_retired_solutions_blocked_before_output_entry_writes(self) -> None:
        import main as entry_main
        from config import ProjectConfig, RETIRED_ANALYSIS_SOLUTIONS

        for expected in (
            "ase_native_low_k_validation",
            "ase_rfa_validation",
            "ase_rfa_weighted_validation",
            "sol145_benchmark",
            "sol144_cbaero_hybrid",
            "skin_flange_connection_revision",
        ):
            self.assertIn(expected, RETIRED_ANALYSIS_SOLUTIONS)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should_not_exist"
            for sol in (
                "ase_native_low_k_validation",
                "ase_rfa_validation",
                "ase_rfa_weighted_validation",
                "sol145_benchmark",
                "sol144_cbaero_hybrid",
                "skin_flange_connection_revision",
            ):
                cfg = ProjectConfig(analysis_solution=sol, output_dir=str(out_dir))
                with self.assertRaisesRegex(ValueError, "retired"):
                    cfg.validate()
                with self.assertRaisesRegex(ValueError, "retired"):
                    entry_main.run_case_from_config(cfg, run_sol144=False)
                self.assertFalse(out_dir.exists(), f"output_entry touched {out_dir} for retired {sol}")

    def test_default_project_config_and_solution_override_order(self) -> None:
        import main as entry_main
        from config import ProjectConfig

        default_cfg = ProjectConfig.from_json(baseline.REPO_ROOT / "project_config.json")
        self.assertEqual(default_cfg.analysis_solution, "sol103")
        self.assertEqual(default_cfg.output_dir, "output/MA37B_RT_default_baseline")

        with tempfile.TemporaryDirectory() as tmp:
            retired_json = Path(tmp) / "retired.json"
            payload = default_cfg.to_dict()
            payload["analysis_solution"] = "skin_flange_connection_revision"
            retired_json.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "retired"):
                ProjectConfig.from_json(retired_json)
            captured = {}

            def fake_run(cfg, *, run_sol144=False):
                captured["solution"] = cfg.analysis_solution
                captured["sol103"] = cfg.sol103_enabled
                return {"status": "OK"}

            with patch.object(entry_main, "run_case_from_config", side_effect=fake_run):
                res = entry_main.run_case(retired_json, solution="sol103")
            self.assertEqual(res, {"status": "OK"})
            self.assertEqual(captured, {"solution": "sol103", "sol103": True})

    def test_node_hard_caps_default_tokens_and_policy_from_registry(self) -> None:
        custom_3389 = {"node": "3389", "max_total_threads": 300, "max_parallel_tokens": 300, "max_workers": 100}
        budget = cluster.validate_node_budget(custom_3389, jobs=80, smp=4)
        self.assertEqual(budget["total_threads"], 224)
        self.assertEqual(budget["workers"], 56)
        custom_6002 = {"node": "6002", "max_total_threads": 72, "max_parallel_tokens": 72, "max_workers": 32}
        self.assertEqual(cluster.validate_node_budget(custom_6002, jobs=30, smp=4)["total_threads"], 68)
        tightened = {"node": "3389", "max_total_threads": 32, "max_parallel_tokens": 32, "max_workers": 32}
        self.assertEqual(cluster.validate_node_budget(tightened, jobs=50, smp=4)["total_threads"], 32)
        omitted_tokens = {"node": "6002", "max_total_threads": 72, "max_workers": 32}
        self.assertEqual(
            cluster.validate_node_budget(
                omitted_tokens,
                jobs=30,
                smp=3,
                default_max_parallel_tokens=cluster.DEFAULT_MAX_PARALLEL_TOKENS,
            )["total_threads"],
            30,
        )
        from Nastran.ch5_rt_ase.remote_runner import resource_plan
        self.assertEqual(
            resource_plan(
                {"remote": {"node": "6002", "max_total_threads": 72, "max_workers": 32, "max_licenses": 32, "smp_per_job": 3}},
                jobs=30,
            )["total_threads"],
            30,
        )

        fake_paramiko = MagicMock()
        c_def = _FakeSSHClient()
        fake_paramiko.SSHClient.return_value = c_def
        fake_paramiko.RejectPolicy.return_value = "REJECT"
        fake_paramiko.AutoAddPolicy.return_value = "AUTO"
        with patch.dict(sys.modules, {"paramiko": fake_paramiko}):
            cluster.open_ssh_client(
                {"host": "h", "port": 6002, "username": "u", "default_host_key_policy": "reject"},
                password="secret",
            )
        self.assertEqual(c_def.policy, "REJECT")

    def test_m6_remote_matlab_upload_manifest_authorization_and_empty_targets(self) -> None:
        from Nastran.ch5_rt_ase import m6_symmetric_pipeline as m6
        from Nastran.ch5_rt_ase.m2_fit import audit_rfa_cache_entry

        with self.assertRaisesRegex(ValueError, "--run"):
            m6._generate_rigid_references_6002(["PF_D_star"], run=False, solver_enabled=True)
        with self.assertRaisesRegex(ValueError, "solver_enabled"):
            m6._generate_rigid_references_6002(["PF_D_star"], run=True, solver_enabled=False)

        uploaded: list[str] = []
        downloaded: list[str] = []
        matlab_scripts: list[str] = []

        class FakeNodeClient:
            def __init__(self, node: str) -> None:
                self.node = node

            def upload(self, local: Path, rel: str) -> None:
                uploaded.append(rel)

            def download(self, rel: str, local: Path) -> None:
                downloaded.append(rel)

            def close(self) -> None:
                pass

        with patch.object(m6.dnr, "NodeClient", FakeNodeClient), \
             patch.object(m6, "_run_remote_6002_matlab", side_effect=lambda body, name, timeout=600: matlab_scripts.append(body)):
            m6._generate_rigid_references_6002(["PF_D_star"], run=True, solver_enabled=True)
        self.assertIn("m6_symmetric_c5_closing/matlab_src/ch5_rt_m6_reference.m", uploaded)
        self.assertIn("m6_symmetric_c5_closing/matlab_src/ch5_rt_build_reference.m", uploaded)
        self.assertIn("which('ch5_rt_build_reference')", matlab_scripts[0])

        with self.assertRaisesRegex(ValueError, "at least one hypersonic target"):
            m6.stage_piston_fit({"solver_enabled": True}, [])
        with self.assertRaisesRegex(ValueError, "at least one low/mid-Mach target"):
            m6.stage_collect_finish_pk({"solver_enabled": True}, ["PM_D_star_Ma8p0"])

        sample_tasks = [
            {"relative_case": f"m6_symmetric_c5_closing/PF_D_star/gaf_sub7_Ma0p6_shards/k{idx:02d}", "deck": "main_sol145.bdf"}
            for idx in range(1, 29)
        ] + [
            {"relative_case": f"m6_symmetric_c5_closing/PM_D_star_Ma0p6/gaf_sub7_Ma0p6_shards/k{idx:02d}", "deck": "main_sol145.bdf"}
            for idx in range(1, 29)
        ]
        filtered = m6._filter_tasks_by_shapes(sample_tasks, ["PM_D_star_Ma0p6"])
        self.assertEqual(len(filtered), 28)
        self.assertTrue(all("PM_D_star_Ma0p6" in t["relative_case"] for t in filtered))

        with tempfile.TemporaryDirectory() as tmp:
            gaf_dir = Path(tmp) / "gaf_sub7_Ma0p6"
            gaf_dir.mkdir()
            (gaf_dir / "rfa_final_validation.json").write_text('{"status": "PASS"}', encoding="utf-8")
            (gaf_dir / "rfa_holdout_validation.json").write_text('{"status": "HOLDOUT_PASS_PENDING_FINAL_BLIND", "order": 12, "holdout_score": 0.5}', encoding="utf-8")
            res_incomplete = audit_rfa_cache_entry(gaf_dir, require_training_msp=True)
            self.assertFalse(res_incomplete["reusable"])
            self.assertEqual(res_incomplete["status"], "FAIL")
            (gaf_dir / "ms_holdout_selected.npz").write_bytes(b"placeholder")
            res = audit_rfa_cache_entry(gaf_dir, require_training_msp=True)
            self.assertFalse(res["reusable"])
            self.assertEqual(res["status"], "NEEDS_REVERIFY")
            (gaf_dir / "rfa_holdout_validation.json").write_text(
                '{"status": "HOLDOUT_PASS_PENDING_FINAL_BLIND", "order": 12, "holdout_score": 0.5, "pole_preservation": {"training_msp_pass": true}}',
                encoding="utf-8",
            )
            res_ok = audit_rfa_cache_entry(gaf_dir, require_training_msp=True)
            self.assertTrue(res_ok["reusable"])
            self.assertEqual(res_ok["status"], "PASS")
            self.assertTrue(res_ok["training_msp_pass"])

    def test_doe_fluent_package_isolated_subprocess_import(self) -> None:
        import subprocess

        proc = subprocess.run(
            [sys.executable, "-B", "-c", "import DOE_Calcu_process.ma37b_rt_fluent_package as pkg; assert pkg.STATES"],
            cwd=str(baseline.REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"Isolated import failed:\n{proc.stderr}")

    def test_rfa_cache_fail_closed_and_offline_verification_chain(self) -> None:
        import numpy as np
        from Nastran.ch5_rt_ase import m2_fit, native_checks

        with tempfile.TemporaryDirectory() as tmp:
            gaf_dir = Path(tmp) / "gaf_sub7_Ma0p6"
            gaf_dir.mkdir()
            np.savez_compressed(
                gaf_dir / "ms_holdout_selected.npz",
                polynomial=np.zeros((3, 18, 22)),
                D=np.zeros((18, 2)),
                E=np.zeros((2, 22)),
                beta=np.array([0.5, 1.5]),
            )
            np.savez_compressed(
                gaf_dir / "physical_gaf.npz",
                mach=0.6,
                cref_m=8.0,
                M_phys=np.eye(18),
                K_phys_E0=np.eye(18),
                k=np.array([0.01, 0.1, 0.5]),
                Q=np.zeros((3, 18, 22), dtype=complex),
                Q0=np.zeros((18, 22)),
                roles=np.array(["train", "holdout", "final_blind"]),
            )
            valid_hold = '{"status": "HOLDOUT_PASS_PENDING_FINAL_BLIND", "order": 12, "holdout_score": 0.4}'
            valid_final = '{"status": "PASS", "order": 12}'

            # 1) Final exists, holdout missing -> FAIL across fit_case & finalize_case
            (gaf_dir / "rfa_final_validation.json").write_text(valid_final, encoding="utf-8")
            for fn in (
                lambda: m2_fit.fit_case(gaf_dir, decoupled=True),
                lambda: m2_fit.finalize_case(None, gaf_dir),
                lambda: native_checks.rfa_native_pk({"aero": {"subdivision": 7}}, gaf_dir, 7),
            ):
                with self.assertRaises(m2_fit.RFACacheError) as ctx:
                    fn()
                self.assertEqual(ctx.exception.cache_status, "CACHE_VALIDATION_FAIL")

            # 2) Final PASS + Holdout FAIL contradiction -> FAIL
            (gaf_dir / "rfa_holdout_validation.json").write_text(
                '{"status": "HOLDOUT_FAIL", "order": 12, "holdout_score": 1.4}',
                encoding="utf-8",
            )
            with self.assertRaises(m2_fit.RFACacheError) as ctx:
                m2_fit.fit_case(gaf_dir, decoupled=True)
            self.assertEqual(ctx.exception.cache_status, "CACHE_VALIDATION_FAIL")

            # 3) Explicit false and string "false" -> FAIL (never truthy!)
            for bad_val in ("false", '"false"', "1"):
                (gaf_dir / "rfa_holdout_validation.json").write_text(
                    '{"status": "HOLDOUT_PASS_PENDING_FINAL_BLIND", "order": 12, "holdout_score": 0.4, '
                    f'"pole_preservation": {{"training_msp_pass": {bad_val}}}}}',
                    encoding="utf-8",
                )
                for fn in (
                    lambda: m2_fit.fit_case(gaf_dir, decoupled=True),
                    lambda: m2_fit.finalize_case(None, gaf_dir),
                    lambda: m2_fit.export_hybrid_packet(None, gaf_dir),
                ):
                    with self.assertRaises(m2_fit.RFACacheError) as ctx:
                        fn()
                    self.assertEqual(ctx.exception.cache_status, "CACHE_VALIDATION_FAIL")

            # 4) Legacy cache without field + offline verification PASS -> full chain succeeds without disk write
            (gaf_dir / "rfa_holdout_validation.json").write_text(valid_hold, encoding="utf-8")
            before_final = (gaf_dir / "rfa_final_validation.json").read_bytes()
            fake_cfg = {"conditions": [{"mach": 0.6, "E_GPa": 70.0, "speed_m_s": 192.3, "q_nom_Pa": 13613.0}]}
            with patch.object(
                m2_fit,
                "verify_rfa_training_msp_offline",
                return_value={"training_msp_pass": True, "minimum_training_mac": 0.998},
            ):
                hold_out = m2_fit.fit_case(gaf_dir, decoupled=True, config=fake_cfg)
                final_out = m2_fit.finalize_case(fake_cfg, gaf_dir)
            self.assertEqual(hold_out["cache_audit_status"], "VERIFIED_OFFLINE_PASS")
            self.assertTrue(hold_out["training_msp_pass"])
            self.assertEqual(final_out["cache_audit_status"], "VERIFIED_OFFLINE_PASS")
            self.assertTrue(final_out["training_msp_pass"])
            self.assertEqual((gaf_dir / "rfa_final_validation.json").read_bytes(), before_final)

    def test_m6_expected_manifest_completeness_modal_missing_and_unconverged_poles(self) -> None:
        import numpy as np
        from Nastran.ch5_rt_ase import m6_symmetric_pipeline as m6
        from Nastran.ch5_rt_ase import ms_rfa

        # 1) Partial PK manifest with only 1 shape MUST be rejected when full 6-condition set is requested
        one_pk = [{"relative_case": "m6_symmetric_c5_closing/PM_D_star_Ma0p6/pk_sweep_sub7_Ma0p6", "deck": "main_sol145.bdf"}]
        self.assertEqual(len(m6._filter_tasks_by_shapes(one_pk, ["PM_D_star_Ma0p6"], kind="pk")), 1)
        with self.assertRaisesRegex(ValueError, "Incomplete task manifest"):
            m6._filter_tasks_by_shapes(one_pk, list(m6.ALL_SHAPES), kind="pk")
        # Duplicate task rejected
        with self.assertRaisesRegex(ValueError, "Duplicate tasks"):
            m6._filter_tasks_by_shapes(one_pk + one_pk, ["PM_D_star_Ma0p6"], kind="pk")
        # Partial GAF with missing shard k28 rejected
        partial_gaf = [
            {"relative_case": f"m6_symmetric_c5_closing/PM_D_star_Ma0p6/gaf_sub7_Ma0p6_shards/k{idx:02d}"}
            for idx in range(1, 28)
        ]
        with self.assertRaisesRegex(ValueError, "Incomplete task manifest"):
            m6._filter_tasks_by_shapes(partial_gaf, ["PM_D_star_Ma0p6"], kind="gaf")

        # 2) Missing modal_basis.mat must fail _gaf_cache_matches_modal, and _assemble_fit_pk_one must protect existing RFA files without --refit
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "PM_D_star_Ma0p6"
            gaf_dir = case / "gaf_sub7_Ma0p6"
            gaf_dir.mkdir(parents=True)
            (gaf_dir / "sharded_assembly_audit.json").write_text(
                '{"status": "PASS", "shard_count": 28, "max_mass_projection_diff": 0.0, '
                '"max_stiffness_projection_diff": 0.0, "relative_case": "m6/PM_D_star_Ma0p6/gaf_sub7_Ma0p6"}',
                encoding="utf-8",
            )
            np.savez_compressed(gaf_dir / "physical_gaf.npz", mach=0.6, M_phys=np.eye(18), K_phys_E0=np.eye(18))
            np.savez_compressed(gaf_dir / "gust_training_kernel.npz", k=np.array([0.1]), Q=np.zeros((1, 18, 1)))
            self.assertFalse(m6._gaf_cache_matches_modal(gaf_dir, case, "PM_D_star_Ma0p6", 0.6, 7))

            (gaf_dir / "rfa_final_validation.json").write_text('{"status": "PASS"}', encoding="utf-8")
            with patch.object(m6, "m6_root", return_value=Path(tmp)), \
                 patch.object(m6, "contained", side_effect=lambda p: Path(p)):
                with self.assertRaisesRegex(ValueError, "--refit"):
                    m6._assemble_fit_pk_one({"conditions": []}, "PM_D_star_Ma0p6", 0.6, 7, refit=False)
            self.assertTrue((gaf_dir / "rfa_final_validation.json").is_file())

        # 3) Non-converging training reference pole must raise ValueError instead of returning last iterate
        k = np.array([0.05, 0.2, 0.6, 1.2])
        q_osc = np.zeros((4, 18, 18), dtype=complex)
        mass = np.eye(18)
        stiff = np.diag([0.0] * 6 + [float((2.0 * np.pi * (5.0 + i)) ** 2) for i in range(12)])
        calls = {"n": 0}

        def nonconverging_eig(a, b):
            calls["n"] += 1
            shift = 1.0 if (calls["n"] % 2 == 0) else -1.0
            vals = np.array([1j * (40.0 + shift + i) for i in range(36)], dtype=complex)
            vecs = np.eye(36, dtype=complex)
            return vals, vecs

        with patch.object(ms_rfa.linalg, "eig", side_effect=nonconverging_eig):
            with self.assertRaisesRegex(ValueError, "failed to converge within 120 iterations"):
                ms_rfa._training_pole_targets(k, q_osc, mass, stiff, pressure=1e4, tau=0.02)


if __name__ == "__main__":
    unittest.main()
