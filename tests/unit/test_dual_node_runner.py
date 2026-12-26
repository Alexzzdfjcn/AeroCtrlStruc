"""Offline unit tests for dual-node Nastran dispatcher budgets and worker rendering."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from Nastran.ch5_rt_ase import dual_node_runner as dnr
from Nastran.ch5_rt_ase.dual_node_runner import render_remote_worker, validate_node_budget


class DualNodeRunnerTests(unittest.TestCase):
    def test_3389_budget_caps_at_224_threads_and_32_licenses(self) -> None:
        b1 = validate_node_budget("3389", jobs=116, smp=1)
        self.assertEqual(b1, {"workers": 32, "smp": 1, "total_threads": 32})
        b = validate_node_budget("3389", jobs=116, smp=3)
        self.assertLessEqual(b["total_threads"], 32)
        self.assertEqual(b, {"workers": 10, "smp": 3, "total_threads": 30})
        b4 = validate_node_budget("3389", jobs=16, smp=4)
        self.assertEqual(b4, {"workers": 8, "smp": 4, "total_threads": 32})
        b6 = validate_node_budget("3389", jobs=8, smp=6)
        self.assertEqual(b6, {"workers": 5, "smp": 6, "total_threads": 30})

    def test_6002_budget_caps_at_32_tokens(self) -> None:
        b = validate_node_budget("6002", jobs=52, smp=3)
        self.assertLessEqual(b["total_threads"], 32)
        self.assertEqual(b, {"workers": 10, "smp": 3, "total_threads": 30})
        b6 = validate_node_budget("6002", jobs=4, smp=6)
        self.assertEqual(b6, {"workers": 4, "smp": 6, "total_threads": 24})

    def test_3389_worker_sources_env_and_uses_nvme_scratch(self) -> None:
        src = render_remote_worker("3389")
        self.assertIn("msc_nastran_2024_2.env", src)
        self.assertIn("/tmp/nastran_scr_panx", src)
        self.assertIn("MAX_THREADS = 224", src)
        self.assertIn("MAX_TOKENS = 32", src)
        compile(src, "dual_worker_3389.py", "exec")
        src6 = render_remote_worker("6002")
        self.assertIn("MAX_TOKENS = 32", src6)
        compile(src6, "dual_worker_6002.py", "exec")

    def test_submit_batch_uploads_replay_op4_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "PM_D_star_Ma0p6/pk_sweep_sub7_Ma0p6"
            case.mkdir(parents=True)
            (case / "main_sol145.bdf").write_text("SOL 145\nENDDATA\n", encoding="ascii")
            (case / "native_basis_replay.op4").write_text("OP4", encoding="ascii")
            uploaded: list[str] = []

            class FakeClient:
                def __init__(self, node: str) -> None:
                    self.node = node
                    self.spec = dnr.NODE_SPECS[node]

                def remote_path(self, rel: str) -> str:
                    return f"/remote/{rel}"

                def read_json(self, rel: str):
                    raise FileNotFoundError(rel)

                def upload(self, local: Path, rel: str) -> None:
                    uploaded.append(rel)

                def upload_text(self, text: str, rel: str) -> None:
                    pass

                def command(self, cmd: str, *, timeout: int = 120) -> str:
                    return "12345\n"

                def close(self) -> None:
                    pass

            task = {"relative_case": "m6/PM_D_star_Ma0p6/pk_sweep_sub7_Ma0p6", "deck": "main_sol145.bdf", "required": []}
            with mock.patch.object(dnr, "NodeClient", FakeClient):
                with self.assertRaises(ValueError):
                    dnr.submit_batch("3389", root, "m6", [task], "test_pk", smp=4, max_workers=1)
                with self.assertRaises(ValueError):
                    dnr.submit_batch("3389", root, "m6", [task], "test_pk", smp=4, max_workers=1, run=True, solver_enabled=False)
                dnr.submit_batch("3389", root, "m6", [task], "test_pk", smp=4, max_workers=1, run=True)
            self.assertIn("m6/PM_D_star_Ma0p6/pk_sweep_sub7_Ma0p6/main_sol145.bdf", uploaded)
            self.assertIn("m6/PM_D_star_Ma0p6/pk_sweep_sub7_Ma0p6/native_basis_replay.op4", uploaded)

    def test_collect_batch_redownloads_same_size_artifact_on_new_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "PM_D_star_Ma0p6/sol103"
            case.mkdir(parents=True)
            (case / "solver_state.json").write_text(
                '{"status": "PASS", "started_epoch": 100.0, "finished_epoch": 120.0}\n',
                encoding="utf-8",
            )
            (case / "main_sol103.op2").write_bytes(b"OLD4")
            downloaded: list[str] = []

            class FakeCollectClient:
                def __init__(self, node: str) -> None:
                    self.node = node

                def read_json(self, rel: str):
                    return {"status": "PASS", "started_epoch": 200.0, "finished_epoch": 225.0}

                def stat_size(self, rel: str) -> int | None:
                    if rel.endswith(("main_sol103.op2", "main_sol103.f06", "main_sol103.log")):
                        return 4  # Same byte size as stale local file!
                    if rel.endswith("solver_state.json"):
                        return 60
                    return None

                def download(self, rel: str, dst: Path) -> None:
                    downloaded.append(rel)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if rel.endswith("solver_state.json"):
                        dst.write_text('{"status": "PASS", "started_epoch": 200.0, "finished_epoch": 225.0}\n', encoding="utf-8")
                    else:
                        dst.write_bytes(b"NEW4")

                def close(self) -> None:
                    pass

            task = {"relative_case": "m6/PM_D_star_Ma0p6/sol103", "deck": "main_sol103.bdf", "required": ["main_sol103.op2"]}
            with mock.patch.object(dnr, "NodeClient", FakeCollectClient):
                dnr.collect_batch("3389", root, "m6", [task])
            self.assertIn("m6/PM_D_star_Ma0p6/sol103/main_sol103.op2", downloaded)
            self.assertEqual((case / "main_sol103.op2").read_bytes(), b"NEW4")

    def test_collect_batch_interrupted_op4_retries_and_missing_required_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "PM_D_star_Ma0p6/gaf_sub7_Ma0p6_shards/k01"
            case.mkdir(parents=True)
            (case / "solver_state.json").write_text(
                '{"status": "PASS", "started_epoch": 10.0, "finished_epoch": 20.0}\n',
                encoding="utf-8",
            )
            (case / "gaf_001.op4").write_bytes(b"STALE888")
            fail_once = {"boom": True}

            class FlakyOP4Client:
                def __init__(self, node: str) -> None:
                    self.node = node

                def read_json(self, rel: str):
                    return {"status": "PASS", "started_epoch": 50.0, "finished_epoch": 75.0}

                def stat_size(self, rel: str) -> int | None:
                    if rel.endswith(("main_sol145.f06", "main_sol145.log", "gaf_001.op4")):
                        return 8  # Same size as STALE888!
                    if rel.endswith("solver_state.json"):
                        return 64
                    return None

                def download(self, rel: str, dst: Path) -> None:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if rel.endswith("gaf_001.op4"):
                        if fail_once["boom"]:
                            fail_once["boom"] = False
                            raise IOError("Simulated SFTP drop during OP4 download")
                        dst.write_bytes(b"FRESH888")
                    elif rel.endswith("solver_state.json"):
                        dst.write_text('{"status": "PASS", "started_epoch": 50.0, "finished_epoch": 75.0}\n', encoding="utf-8")
                    else:
                        dst.write_bytes(b"LOGDATA8")

                def close(self) -> None:
                    pass

            task = {
                "relative_case": "m6/PM_D_star_Ma0p6/gaf_sub7_Ma0p6_shards/k01",
                "deck": "main_sol145.bdf",
                "required": ["gaf_001.op4"],
            }
            with mock.patch.object(dnr, "NodeClient", FlakyOP4Client), \
                 mock.patch.object(dnr, "output_path", side_effect=lambda p: Path(p)):
                with self.assertRaises(IOError):
                    dnr.collect_batch("3389", root, "m6", [task])
                # solver_state.json must NOT have been committed before gaf_001.op4 finished!
                self.assertFalse((case / "solver_state.json").is_file())
                res = dnr.collect_batch("3389", root, "m6", [task])
            self.assertEqual(res[0]["status"], "PASS")
            self.assertEqual((case / "gaf_001.op4").read_bytes(), b"FRESH888")
            self.assertTrue((case / "solver_state.json").is_file())

            # Now test remote PASS with missing required gaf_001.op4 -> must downgrade to FAIL
            class MissingReqClient(FlakyOP4Client):
                def stat_size(self, rel: str) -> int | None:
                    if rel.endswith("gaf_001.op4"):
                        return None
                    return super().stat_size(rel)

            with mock.patch.object(dnr, "NodeClient", MissingReqClient), \
                 mock.patch.object(dnr, "output_path", side_effect=lambda p: Path(p)):
                bad = dnr.collect_batch("3389", root, "m6", [task])
            self.assertEqual(bad[0]["status"], "FAIL")
            self.assertIn("gaf_001.op4", bad[0]["reason"])


if __name__ == "__main__":
    unittest.main()
