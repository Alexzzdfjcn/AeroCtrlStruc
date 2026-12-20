"""Offline unit tests for MS-RFA initializer selection and optional rank forwarding."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from Nastran.ch5_rt_ase import m2_fit, ms_rfa


class TestM6RfaSelection(unittest.TestCase):
    def test_fit_decoupled_evaluates_all_initializers_and_picks_lowest_score_within_smallest_passing_rank(self) -> None:
        k = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
        roles = np.array(["train", "train", "holdout", "train", "holdout"])
        samples = np.ones((5, 18, 22), dtype=complex)
        zero = np.ones((18, 22), dtype=float)
        mech = dict(mass=np.eye(18), stiffness=np.eye(18), pressure=1.0, tau=0.1, cref=1.0)
        calls: list[tuple[int, str]] = []

        def fake_fit_rank(_k, _q, _z, rank, **_kw):
            init = _kw["initializer"]
            calls.append((rank, init))
            tag = float(rank) + (0.1 if init == "random" else 0.2)
            hc = dict(polynomial=np.full((3, 18, 22), tag), D=np.zeros((18, rank)), E=np.zeros((rank, 22)), beta=np.ones(rank))
            return hc, [0.0]

        score_map = {
            (12, "random"): 0.015,
            (12, "roger"): 0.012,
            (16, "random"): 0.0095,
            (16, "roger"): 0.0045,
        }

        def fake_preserve(hc, *_args):
            return hc, {"minimum_training_mac": 0.999}

        def fake_block_errors(_actual, pred, _n):
            tag = round(float(np.real(pred[0, 0, 0])), 1)
            rank = int(tag)
            init = "random" if abs(tag - rank - 0.1) < 0.05 else "roger"
            rms = score_map[(rank, init)]
            return {
                "hh": {"rms_relative": rms * 0.5, "point_max_relative": rms},
                "hdelta": {"rms_relative": rms, "point_max_relative": rms * 1.5},
                "hg": {"rms_relative": 0.0, "point_max_relative": 0.0},
            }

        fake_gust = dict(Ag=np.array([[-1.0]]), Bg=np.array([[1.0]]), Cg=np.zeros((18, 1)), Dg=np.ones((18, 1)))
        with (
            mock.patch.object(ms_rfa, "_fit_rank", side_effect=fake_fit_rank),
            mock.patch.object(ms_rfa, "preserve_training_poles", side_effect=fake_preserve),
            mock.patch.object(ms_rfa, "block_errors", side_effect=fake_block_errors),
            mock.patch.object(ms_rfa, "evaluate_hc", side_effect=lambda hc, p: np.broadcast_to(hc["polynomial"][0:1], (len(p), 18, 22))),
            mock.patch.object(ms_rfa, "fit_gust", return_value=fake_gust),
            mock.patch.object(ms_rfa, "gust_evaluate", side_effect=lambda _g, p: np.ones((len(p), 18, 1))),
            mock.patch.object(ms_rfa, "gust_out_of_band_audit", return_value={"bounded": True}),
        ):
            _, result = ms_rfa.fit_decoupled(k, samples, roles, zero, ranks=(12, 16, 20), gust_blocks=(2,), mechanical=mech)

        self.assertEqual(calls, [(12, "random"), (12, "roger"), (16, "random"), (16, "roger")])
        self.assertEqual(result["order"], 16)
        self.assertAlmostEqual(result["holdout_score"], 0.45, places=6)
        self.assertEqual(result["status"], "HOLDOUT_PASS_PENDING_FINAL_BLIND")

    def test_fit_decoupled_rejects_candidate_failing_training_msp_gate(self) -> None:
        k = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
        roles = np.array(["train", "train", "holdout", "train", "holdout"])
        samples = np.ones((5, 18, 22), dtype=complex)
        zero = np.ones((18, 22), dtype=float)
        mech = dict(mass=np.eye(18), stiffness=np.eye(18), pressure=1.0, tau=0.1, cref=1.0)

        def fake_fit_rank(_k, _q, _z, rank, **_kw):
            init = _kw["initializer"]
            tag = float(rank) + (0.1 if init == "random" else 0.2)
            hc = dict(polynomial=np.full((3, 18, 22), tag), D=np.zeros((18, rank)), E=np.zeros((rank, 22)), beta=np.ones(rank))
            return hc, [0.0]

        def fake_preserve(hc, *_args):
            tag = round(float(np.real(hc["polynomial"][0, 0, 0])), 1)
            is_roger = abs(tag - int(tag) - 0.2) < 0.05
            return hc, {"minimum_training_mac": 0.999, "training_msp_pass": not is_roger}

        def fake_block_errors(_actual, pred, _n):
            tag = round(float(np.real(pred[0, 0, 0])), 1)
            is_roger = abs(tag - int(tag) - 0.2) < 0.05
            rms = 0.0052 if is_roger else 0.0098
            return {
                "hh": {"rms_relative": rms * 0.5, "point_max_relative": rms},
                "hdelta": {"rms_relative": rms, "point_max_relative": rms * 1.5},
                "hg": {"rms_relative": 0.0, "point_max_relative": 0.0},
            }

        fake_gust = dict(Ag=np.array([[-1.0]]), Bg=np.array([[1.0]]), Cg=np.zeros((18, 1)), Dg=np.ones((18, 1)))
        with (
            mock.patch.object(ms_rfa, "_fit_rank", side_effect=fake_fit_rank),
            mock.patch.object(ms_rfa, "preserve_training_poles", side_effect=fake_preserve),
            mock.patch.object(ms_rfa, "block_errors", side_effect=fake_block_errors),
            mock.patch.object(ms_rfa, "evaluate_hc", side_effect=lambda hc, p: np.broadcast_to(hc["polynomial"][0:1], (len(p), 18, 22))),
            mock.patch.object(ms_rfa, "fit_gust", return_value=fake_gust),
            mock.patch.object(ms_rfa, "gust_evaluate", side_effect=lambda _g, p: np.ones((len(p), 18, 1))),
            mock.patch.object(ms_rfa, "gust_out_of_band_audit", return_value={"bounded": True}),
        ):
            _, result = ms_rfa.fit_decoupled(k, samples, roles, zero, ranks=(28,), gust_blocks=(2,), mechanical=mech)

        self.assertEqual(result["status"], "HOLDOUT_PASS_PENDING_FINAL_BLIND")
        self.assertAlmostEqual(result["holdout_score"], 0.98, places=6)
        self.assertTrue(result["pole_preservation"]["training_msp_pass"])

    def test_fit_case_forwards_optional_ranks(self) -> None:
        captured: list[dict] = []

        def fake_decoupled(*_args, **kwargs):
            captured.append(dict(kwargs))
            return {"beta": np.ones(1)}, {"status": "HOLDOUT_PASS_PENDING_FINAL_BLIND", "order": 12, "holdout_score": 0.5, "holdout": {}}

        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "piston_test"
            case.mkdir()
            np.savez(
                case / "physical_gaf.npz",
                k=np.array([0.1, 0.2]),
                Q=np.ones((2, 18, 22), dtype=complex),
                roles=np.array(["train", "holdout"]),
                Q0=np.ones((18, 22)),
                x_ref_basic_m=10.0,
            )
            with mock.patch.object(m2_fit, "fit_decoupled", side_effect=fake_decoupled):
                m2_fit.fit_case(case, decoupled=True)
                m2_fit.fit_case(case, decoupled=True, ranks=(12, 16, 28))

        self.assertNotIn("ranks", captured[0])
        self.assertEqual(captured[1]["ranks"], (12, 16, 28))


if __name__ == "__main__":
    unittest.main()
