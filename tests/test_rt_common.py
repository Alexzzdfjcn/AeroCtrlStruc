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
            n3389 = cluster.get_node_spec("3389", profile="ch5_sym")
            self.assertEqual(n3389["max_total_threads"], 64)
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
        self.assertEqual(cluster.validate_node_budget("3389", 100, 3), {"workers": 21, "smp": 3, "total_threads": 63})
        self.assertEqual(cluster.validate_node_budget("6002", 50, 3), {"workers": 10, "smp": 3, "total_threads": 30})
        self.assertEqual(cluster.validate_node_budget("6002", 50, 1, max_licenses=16)["workers"], 16)
        for bad_jobs, bad_smp in ((True, 1), (1, True), (-1, 1), (1, 0), (1, 65)):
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

        ch4_remote.validate_thread_budget(24, 3)
        ch4_remote.validate_thread_budget(25, 1)
        for bad_w, bad_s in ((True, 1), (0, 1), (1, 0), (24, 4), (33, 1)):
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


if __name__ == "__main__":
    unittest.main()
