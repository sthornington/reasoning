"""Protect the distinction between isolated weight corrections and native rollouts."""

import tempfile
import unittest
from pathlib import Path

import dense_stream_path_report as live
import dense_stream_projection as local

t = live.path


class PathTest(unittest.TestCase):
    def test_ratio_includes_RMS_change_on_retained_columns(self):
        import numpy as np

        rng = np.random.default_rng(37)
        raw = rng.normal(size=(768, 3072))
        gain = rng.normal(size=3072)
        raw[:, -256:] *= 2.5
        width = 11
        w = rng.normal(size=(4, 3072))
        entire = local.plan.reads(raw[512:], gain, 1e-5)
        x, y, scale, _ = local.design(raw, gain, 1e-5, width)
        removed = y @ w[:, -256:].T
        delta = local.target(entire @ w.T, removed, scale)
        self.assertFalse(np.allclose(removed, delta))
        self.assertTrue(np.allclose(delta, entire @ w.T - x @ w[:, :-256].T))

    def test_exported_rank_and_scaling(self):
        import numpy as np

        x = np.ones((3, 5))
        factors = {
            "test.lora_a": np.full((8, 5), 2, dtype="<f2"),
            "test.lora_b": np.full((6, 8), -3, dtype="<f2"),
        }
        self.assertTrue(np.all(local.update(x, factors, "test") == -240))
        factors["test.lora_a"] = factors["test.lora_a"].astype(float)
        with self.assertRaises(ValueError):
            local.update(x, factors, "test")

    def test_all_three_decisions_and_control_replay(self):
        table = {
            local.fold.ZERO: [0.0] * 8,
            live.r.TRUE: [0.4] * 8,
            live.r.SHAM: [0.38] * 8,
            live.r.STATE: [0.32] * 8,
            local.FREE: [0.46] * 8,
            local.ORACLE: [0.96] * 8,
        }
        data = {key: {n: table for n in local.NAMES} for key in live.fold.LAYOUTS}
        self.assertEqual(local.summary(data)[1], [True, True, False])
        table[live.r.SHAM][7] = 0.4
        table[local.FREE][4] = 0.44
        table[local.ORACLE][5] = 0.94
        self.assertEqual(local.summary(data)[1], [False, False, True])
        table[local.fold.ZERO][-1] = 0.01
        with self.assertRaises(ValueError):
            local.summary(data)

    def test_capture_repetition_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as parent:
            f = Path(parent) / "records"
            x = bytes(range(128))
            f.write_bytes(x + b"\x00\x40")
            t.repeats(f, 128, 1)
            self.assertEqual(f.read_bytes(), x)
            with self.assertRaises(ValueError):
                t.repeats(f, 128, 1)
            f.write_bytes(x + b"\x00\x41")
            with self.assertRaises(ValueError):
                t.repeats(f, 128, 1)

    def test_winner_handles_nonverdict_and_ties(self):
        self.assertEqual(t.winner([3, 4, 10, 6]), 10)
        self.assertEqual(t.winner([4, 4, 99999, 3]), 14089)
        self.assertEqual(t.winner([5, 4, 99999, 5]), 57445)
        self.assertEqual(t.winner([5, 4, 10, 5]), 10)
        for x in [float("nan"), 123.5, 14089, -1, 131072]:
            with self.assertRaises(ValueError):
                t.winner([0, 0, x, 0])

    def test_live_metric_target_is_retained_parent(self):
        import numpy as np

        rng = np.random.default_rng(233)
        parent = rng.normal(size=(256, 8))
        cut = rng.normal(size=(256, 8))
        self.assertEqual(live.metrics(parent, cut, parent), [1.0] * 8)
        self.assertEqual(live.metrics(parent, cut, cut), [0.0] * 8)
        mid = live.metrics(parent, cut, (parent + cut) / 2)
        self.assertTrue(np.allclose(mid, 0.75))

    def test_live_decision_keeps_final_separate(self):
        data = {
            "matches": {a: 40 if a == live.r.TRUE else 39 for a in t.ORDER},
            "scores": {
                a: [[0.4 if a == live.r.TRUE else 0.0] * 8 for _ in range(53)]
                for a in t.ORDER
            },
        }
        self.assertEqual(live.summarize(data)[1], [True, True, True])
        data["scores"][live.r.TRUE][-1][5] = 0
        self.assertEqual(live.summarize(data)[1], [True, False, True])
        data["matches"][live.r.SHAM] = 40
        self.assertEqual(live.summarize(data)[1], [True, False, False])
        data["matches"][live.fold.ZERO] = 40
        with self.assertRaises(ValueError):
            live.summarize(data)

    def test_native_dependencies(self):
        jobs = {j.marker: j for j in live.jobs()}
        self.assertEqual(len(jobs), 15)
        for k in live.fold.LAYOUTS:
            self.assertIn(t.marker(k, t.trials.RESTORE), jobs[live.marker(k)].requires)
            self.assertIn(
                t.marker(k, live.r.TRUE), jobs[t.marker(k, t.trials.RESTORE)].requires
            )
            self.assertIn(
                t.marker(k, live.fold.ZERO), jobs[t.marker(k, live.r.TRUE)].requires
            )
            self.assertEqual(t.STRIDE, 4 * (53 * 2816 + 4))
